"""A transcript that grows while people speak: live sound to OpenAI's live model.

The sound of a meeting (what the speakers play and what the microphone hears,
or a recording played at real speed) is cut into turns at the pauses, sent to
OpenAI's live transcription model over one WebSocket, and the text of each
finished turn is appended to a plain file, so it can be read, selected and
copied while the meeting is still running.

The live model does not decide where a turn ends; :class:`PauseDetector` does,
by loudness. Silence is never sent, so a session in a silent room costs
nothing. The same class says who spoke in a turn, the microphone's side or the
speakers', from which of the two devices was loud. One session runs at a time
on a computer, as its own process; other processes (the page, the small
window, a second command) see it through a locked file, read its status file,
and ask things of it with files of their own: to stop, to hear nothing for a
while (pause), to mark this moment in the transcript, to end its paragraphs
after another pause. Its status also says how loud each device is, so that a
session listening to the wrong device is seen and not found out afterwards.

This module is UI-agnostic — it never imports Streamlit. What the API takes
and answers is written down in ``docs/live-mode-spec.md``.
"""

import audioop
import base64
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from array import array
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Protocol

from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus
from websockets.sync.client import connect as _websocket_connect

import audio
import db
import hotkey
import serbian
from checkpoints import try_lock
from config import (
    BASE_DIR,
    LIVE_CAPTURE_BACKLOG_SECONDS,
    LIVE_CHECK_FILENAME,
    LIVE_CHECK_SECONDS,
    LIVE_CHECK_START_SECONDS,
    LIVE_CHUNK_MS,
    LIVE_CLOSE_TIMEOUT_SECONDS,
    LIVE_CONNECT_TIMEOUT_SECONDS,
    LIVE_DELAYS,
    LIVE_DEVICE_AHEAD_MS,
    LIVE_DEVICE_LATE_MS,
    LIVE_FINISH_WAIT_SECONDS,
    LIVE_FRAME_MS,
    LIVE_JOIN_GAP_SECONDS,
    LIVE_JOIN_WORDS,
    LIVE_LANGUAGES,
    LIVE_LEVEL_FLOOR_DBFS,
    LIVE_LEVEL_FULL_DBFS,
    LIVE_LOCK_FILENAME,
    LIVE_LOCK_RETRY_SECONDS,
    LIVE_MARK_FILENAME,
    LIVE_MARK_MAX_CHARS,
    LIVE_MARK_TAKEN_FILENAME,
    LIVE_MAX_TURN_SECONDS,
    LIVE_MIN_SPEECH_MS,
    LIVE_MODEL,
    LIVE_NOISE_FACTOR,
    LIVE_NOISE_WARMUP_MS,
    LIVE_NOISE_WINDOW_MS,
    LIVE_ORDER_WAIT_SECONDS,
    LIVE_PARAGRAPH_FILENAME,
    LIVE_PARAGRAPH_MAX_SECONDS,
    LIVE_PARAGRAPH_PAUSE_MAX,
    LIVE_PARAGRAPH_PAUSE_MIN,
    LIVE_PARAGRAPH_SOFT_SECONDS,
    LIVE_PARAGRAPH_TAKEN_FILENAME,
    LIVE_PAUSE_FILENAME,
    LIVE_PAUSE_MS,
    LIVE_PAUSE_WAIT_SECONDS,
    LIVE_PREROLL_MS,
    LIVE_PRICE_PER_MINUTE,
    LIVE_PROCESS_LOG_FILENAME,
    LIVE_PROCESS_OUT_FILENAME,
    LIVE_RECONNECT_GIVE_UP_MINUTES,
    LIVE_RECONNECT_MAX_WAIT_SECONDS,
    LIVE_RECONNECT_STABLE_SECONDS,
    LIVE_RECONNECT_WAIT_SECONDS,
    LIVE_RENEW_RETRY_SECONDS,
    LIVE_SAMPLE_RATE,
    LIVE_SENTENCE_ABBREVIATIONS,
    LIVE_SESSION_MINUTES,
    LIVE_SHORT_PAUSE_MS,
    LIVE_SILENCE_RMS,
    LIVE_SOFT_TURN_SECONDS,
    LIVE_SOURCE_CAPTURE,
    LIVE_SOURCE_FILE,
    LIVE_START_WAIT_SECONDS,
    LIVE_STATE_RETRY_SECONDS,
    LIVE_STATE_TRIES,
    LIVE_STATUS_FILENAME,
    LIVE_STATUS_INTERVAL_SECONDS,
    LIVE_STOP_FILENAME,
    LIVE_STOP_WAIT_SECONDS,
    LIVE_TRANSCRIPT_PREFIX,
    LIVE_WAIT_POLL_SECONDS,
    LIVE_WHO_BOTH,
    LIVE_WHO_LABELS,
    LIVE_WHO_ME,
    LIVE_WHO_SHARE,
    LIVE_WHO_SWITCH_MS,
    LIVE_WHO_THEM,
    LIVE_WINDOW_HOTKEY,
    LIVE_WINDOW_LOCK_FILENAME,
    LIVE_WINDOW_SHOW_FILENAME,
    LIVE_WINDOW_STANDING,
    LIVE_WS_URL,
    PREFERENCE_SERBIAN_LATIN,
    PROVIDER_OPENAI,
    get_settings,
    split_list,
)
from exceptions import (
    AppError,
    AudioProcessingError,
    FfmpegMissingError,
    LiveError,
    OpenAIAccountError,
)
from logger import get_logger

logger = get_logger(__name__)

_SAMPLE_BYTES = 2
_FRAME_BYTES = LIVE_SAMPLE_RATE * _SAMPLE_BYTES * LIVE_FRAME_MS // 1000
_CHUNK_BYTES = LIVE_SAMPLE_RATE * _SAMPLE_BYTES * LIVE_CHUNK_MS // 1000
_CHUNK_SECONDS = LIVE_CHUNK_MS / 1000
_SECOND_BYTES = LIVE_SAMPLE_RATE * _SAMPLE_BYTES
# The room's level is the third quietest frame of the window, not the
# quietest: one odd frame of nothing (a gap in a stream) is not the room.
_NOISE_RANK = 2
# Error codes that mean the account, not this session: no further request
# would fare better, so the session ends instead of reconnecting.
_ACCOUNT_CODES = {
    "invalid_api_key",
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_not_active",
}
# Refused because nothing (or under 100 ms) was sent before the commit: a
# turn dropped by a reconnect leaves one behind. Nothing is lost by it.
_EMPTY_COMMIT_CODE = "input_audio_buffer_commit_empty"
_BILLING_URL = "platform.openai.com/settings/organization/billing"
_TIME_FORMAT = "%Y-%m-%d %H-%M-%S"

# A session's states in its status file. ``starting``: it holds the lock and
# is connecting to OpenAI; nothing is heard yet.
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_STOPPED = "stopped"
STATE_FAILED = "failed"

# What Settings on the page keeps for every live transcript, by the names it
# is stored under in the history database (the page's widgets use the same).
PREFERENCE_LANGUAGES = "live_languages"
PREFERENCE_DELAY = "live_delay"
PREFERENCE_WHO = "live_who"
WHO_ON = "on"
WHO_OFF = "off"
# Minutes without speech after which a session ends by itself, as a number
# ("0": never), and whether the small window is shown while one runs.
PREFERENCE_QUIET_STOP = "live_quiet_stop"
PREFERENCE_WINDOW = "live_window"
WINDOW_ON = "on"
WINDOW_OFF = "off"
# Whether the small window has a Mark button: only once Settings stores
# ``WINDOW_ON`` (off by default since 2026-12-06: Pause and Copy all only;
# ``live --mark`` marks either way).
PREFERENCE_WINDOW_MARK = "live_window_mark"
# Whether Windows leaves the small window out of screenshots and screen
# sharing (on unless ``WINDOW_OFF`` is stored: the words of the meeting are in
# it), and the shortcut that hides and shows it, as :mod:`hotkey` writes one
# (not stored: :data:`config.LIVE_WINDOW_HOTKEY`; stored empty: none).
PREFERENCE_WINDOW_PRIVATE = "live_window_private"
PREFERENCE_WINDOW_HOTKEY = "live_window_hotkey"
# Whether the small window comes up with the app and stands there with a
# Start button while no session runs (on unless ``WINDOW_OFF`` is stored; the
# owner, 2026-12-28: "once I start this program, this tool appears at once,
# only it does not start the live transcript, it lets me start it").
PREFERENCE_WINDOW_STAY = "live_window_stay"
# The pause in the speech that ends a paragraph, in seconds, as a number.
PREFERENCE_PARAGRAPH_PAUSE = "live_paragraph_pause"
# The names and terms the model should recognise, as the Settings box keeps
# them: commas between them; stored empty: none. The field was taken off the
# page on 2026-12-06 (the owner: "hide it completely, I do not need it") and
# the names then came from ``LIVE_KEYWORDS`` only, where nobody saw what was
# sent; it is back since 2026-12-08 (the owner: "put the names field back in
# Settings"). The switch that hid the field for a few hours
# (``live_keywords_shown``) is not read.
PREFERENCE_KEYWORDS = "live_keywords"

# The devices a loudness can be told of, as a status and a sound check name
# them: what the speakers play, what the microphone hears, and a recording
# played in their place.
SIDE_SPEAKERS = "speakers"
SIDE_MICROPHONE = "microphone"
SIDE_RECORDING = "recording"

# What begins a line of the transcript that is not speech: a moment somebody
# marked, and where the session was paused and went on. (A line that stands
# for speech that is missing begins with "⚠️".)
_MARK_SIGN = "📌"
_PAUSED_SIGN = "⏸️"
_RESUMED_SIGN = "▶️"


@dataclass(frozen=True)
class Step:
    """One thing the pause detector tells the session to do.

    Attributes:
        kind: ``"start"`` (a turn begins ``at`` seconds into the session),
            ``"audio"`` (send these samples), ``"commit"`` (the turn is over,
            ask for its text) or ``"drop"`` (the turn held no speech, discard
            what was sent).
        audio: The samples of an ``"audio"`` step.
        at: Seconds from the session's start: when the turn's speech began,
            for a ``"start"`` step; when it ended (its last loud moment), for
            a ``"commit"`` step.
        who: For a ``"commit"`` step, who spoke in the turn:
            :data:`config.LIVE_WHO_ME`, :data:`config.LIVE_WHO_THEM`,
            :data:`config.LIVE_WHO_BOTH`, or empty when it cannot be told
            (one device only, a recording).
        cut: For a ``"commit"`` step, the turn ended by its length, with
            less quiet than the pause that is set: whoever spoke had not
            stopped, so the paragraph is not over (see
            :meth:`LiveTranscript.turn_ended`).
    """

    kind: str
    audio: bytes = b""
    at: float = 0.0
    who: str = ""
    cut: bool = False


class Sound(bytes):
    """Mixed sound that still knows what each device gave to it.

    Attributes:
        sides: Each device's own samples over the same stretch, as long as
            the mix, in the order the devices were opened: the speakers,
            then the microphone. Empty when the sound did not come from
            several devices.
    """

    sides: tuple[bytes, ...] = ()


def _extend(steps: list[Step], more: list[Step]) -> None:
    """Add steps to a list; neighbouring pieces of sound to send become one."""
    for step in more:
        if step.kind == "audio" and steps and steps[-1].kind == "audio":
            steps[-1] = Step("audio", audio=steps[-1].audio + step.audio)
        else:
            steps.append(step)


class PauseDetector:
    """Cuts a stream of sound into turns of speech, by loudness.

    Feed it mono 16-bit PCM at :data:`config.LIVE_SAMPLE_RATE`; it answers
    with what to send and when a turn is over. Quiet between turns is held
    back, except a short stretch just before speech starts.

    Fed with :class:`Sound` of two devices, it also says who spoke in each
    turn, and ends a turn where the other side takes over, pause or no pause
    (:data:`config.LIVE_WHO_SWITCH_MS`).

    A turn also ends by its length, at the first short quiet once it is
    :data:`config.LIVE_SOFT_TURN_SECONDS` long, so that its final text is
    not waited for longer than that. Such a turn says so (``Step.cut``):
    its speaker has not stopped, and its paragraph goes on.

    Attributes:
        in_turn: True while a turn is open (speech has started and has not
            been committed or dropped).
        heard_ms: Milliseconds of sound fed in so far, silence included.
        sent_ms: Milliseconds of sound passed on for sending.
    """

    def __init__(self, who: bool = True, pause_ms: int = LIVE_PAUSE_MS) -> None:
        """Start idle, with nothing heard.

        Args:
            who: Tell the two sides apart when the sound says what each
                device gave; off, every turn is of nobody known and ends
                only at a pause.
            pause_ms: How much quiet ends a turn (a paragraph), while the
                turn is shorter than :data:`config.LIVE_SOFT_TURN_SECONDS`.
        """
        self.in_turn = False
        self.heard_ms = 0
        self.sent_ms = 0
        self._who = who
        self._pause_ms = pause_ms
        self._rest = b""
        # The speakers' and the microphone's own sound, cut into the same
        # frames as the mix (silence where it is not known).
        self._sides = [b"", b""]
        # Frames in which the other side alone was heard, not yet sent:
        # (frame, loud, whose, when it began).
        self._held: list[tuple[bytes, bool, str, int]] = []
        # The open turn: whose it is, how long each side was heard in it, and
        # when its last loud frame ended.
        self._voice = ""
        self._side_ms = {LIVE_WHO_THEM: 0, LIVE_WHO_ME: 0}
        self._spoke_ms = 0
        self._preroll: deque[bytes] = deque(maxlen=LIVE_PREROLL_MS // LIVE_FRAME_MS)
        self._levels: deque[int] = deque(maxlen=LIVE_NOISE_WINDOW_MS // LIVE_FRAME_MS)
        self._turn_ms = 0
        self._speech_ms = 0
        self._quiet_ms = 0

    def feed(self, pcm: bytes) -> list[Step]:
        """Take the next piece of sound.

        Args:
            pcm: Mono 16-bit samples; any length.

        Returns:
            The steps this piece leads to, in order. Neighbouring pieces of
            sound to send are joined into one step.
        """
        self._take(pcm)
        steps: list[Step] = []
        while len(self._rest) >= _FRAME_BYTES:
            frame, self._rest = self._rest[:_FRAME_BYTES], self._rest[_FRAME_BYTES:]
            them, me = (side[:_FRAME_BYTES] for side in self._sides)
            self._sides = [side[_FRAME_BYTES:] for side in self._sides]
            _extend(steps, self._frame(frame, them, me))
        return steps

    def flush(self) -> list[Step]:
        """End the stream: close the turn that is still open.

        Returns:
            What was held back, if anything, and a commit (or a drop) for an
            open turn; else nothing.
        """
        self._rest = b""
        self._sides = [b"", b""]
        steps = self._release()
        if self.in_turn:
            steps.append(self._close())
        return steps

    def abandon(self) -> None:
        """Forget the open turn without a step (its session is gone)."""
        self.in_turn = False
        self._preroll.clear()
        self._held.clear()

    def set_pause(self, pause_ms: int) -> None:
        """Change how much quiet ends a turn, from this moment on.

        A turn that is open is judged by the new pause as well: the quiet it
        has already had counts.

        Args:
            pause_ms: The new pause (see ``pause_ms`` of the class).
        """
        self._pause_ms = pause_ms

    def skip(self, pcm: bytes) -> None:
        """Let this sound pass unjudged: there is no session to send it to.

        Time goes on (``heard_ms``), so the paragraphs after an outage carry
        the right moment; nothing is sent, counted as sent, or kept.

        Args:
            pcm: Mono 16-bit samples; any length.
        """
        self._take(pcm)
        frames = len(self._rest) // _FRAME_BYTES
        self._rest = self._rest[frames * _FRAME_BYTES :]
        self._sides = [side[frames * _FRAME_BYTES :] for side in self._sides]
        self.heard_ms += frames * LIVE_FRAME_MS
        self._preroll.clear()
        self._held.clear()

    def _take(self, pcm: bytes) -> None:
        """Add a piece of sound to what waits to be cut into frames."""
        sides = getattr(pcm, "sides", ())
        known = (
            self._who
            and len(sides) == len(self._sides)
            and all(len(side) == len(pcm) for side in sides)
        )
        self._rest += pcm
        for index in range(len(self._sides)):
            self._sides[index] += sides[index] if known else bytes(len(pcm))

    def _room(self) -> float:
        """Return the room's own level: the quiet end of the last seconds.

        Taken from every frame, speech included: people pause, and those
        frames are the room. Zero until enough has been heard to tell.
        """
        if len(self._levels) * LIVE_FRAME_MS < LIVE_NOISE_WARMUP_MS:
            return 0.0
        return float(sorted(self._levels)[_NOISE_RANK])

    def _frame(self, frame: bytes, them: bytes, me: bytes) -> list[Step]:
        """Judge one frame and say what follows from it.

        Args:
            frame: The mixed sound.
            them: What the speakers gave to it (silence when not known).
            me: What the microphone gave to it.
        """
        level = audioop.rms(frame, _SAMPLE_BYTES)
        bar = max(LIVE_SILENCE_RMS, self._room() * LIVE_NOISE_FACTOR)
        # The speakers first: without a headset the microphone hears them too.
        voice = ""
        if audioop.rms(them, _SAMPLE_BYTES) >= bar:
            voice = LIVE_WHO_THEM
        elif audioop.rms(me, _SAMPLE_BYTES) >= bar:
            voice = LIVE_WHO_ME
        self._levels.append(level)
        self._held.append((frame, level >= bar, voice, self.heard_ms))
        self.heard_ms += LIVE_FRAME_MS
        steps: list[Step] = []
        if self.in_turn and voice and self._voice and voice != self._voice:
            # The other side, alone. A cough, or the answer? Held back until
            # it has gone on long enough to be the answer; then this turn
            # ends where its own speech ended and the answer begins the next.
            if len(self._held) * LIVE_FRAME_MS < LIVE_WHO_SWITCH_MS:
                return steps
            steps.append(self._close())
        return steps + self._release()

    def _release(self) -> list[Step]:
        """Pass on the frames that were held back, in the turn that is open now."""
        held, self._held = self._held, []
        steps: list[Step] = []
        for frame, loud, voice, began_ms in held:
            _extend(steps, self._step(frame, loud, voice, began_ms))
        return steps

    def _step(self, frame: bytes, loud: bool, voice: str, began_ms: int) -> list[Step]:
        """Take one judged frame into the open turn, or start a turn with it."""
        if not self.in_turn:
            if not loud:
                self._preroll.append(frame)
                return []
            before = b"".join(self._preroll)
            self._preroll.clear()
            self.in_turn = True
            self._turn_ms = (len(before) // _FRAME_BYTES + 1) * LIVE_FRAME_MS
            self._speech_ms = LIVE_FRAME_MS
            self._quiet_ms = 0
            self._spoke_ms = began_ms + LIVE_FRAME_MS
            self._voice = voice
            self._side_ms = {LIVE_WHO_THEM: 0, LIVE_WHO_ME: 0}
            if voice:
                self._side_ms[voice] = LIVE_FRAME_MS
            self.sent_ms += self._turn_ms
            return [
                Step("start", at=began_ms / 1000),
                Step("audio", audio=before + frame),
            ]
        steps = [Step("audio", audio=frame)]
        self.sent_ms += LIVE_FRAME_MS
        self._turn_ms += LIVE_FRAME_MS
        if loud:
            self._speech_ms += LIVE_FRAME_MS
            self._quiet_ms = 0
            self._spoke_ms = began_ms + LIVE_FRAME_MS
        else:
            self._quiet_ms += LIVE_FRAME_MS
        if voice:
            self._side_ms[voice] += LIVE_FRAME_MS
            self._voice = self._voice or voice
        long_turn = self._turn_ms >= LIVE_SOFT_TURN_SECONDS * 1000
        pause = (
            min(self._pause_ms, LIVE_SHORT_PAUSE_MS) if long_turn else self._pause_ms
        )
        if self._quiet_ms >= pause or self._turn_ms >= LIVE_MAX_TURN_SECONDS * 1000:
            # By its length, where the quiet is shorter than the pause that
            # is set: the speaker has not stopped.
            steps.append(self._close(cut=self._quiet_ms < self._pause_ms))
        return steps

    def _close(self, cut: bool = False) -> Step:
        """Leave the open turn: commit it, or drop it when it held no speech.

        Args:
            cut: The turn ends by its length, not by a pause (``Step.cut``).
        """
        self.in_turn = False
        if self._speech_ms < LIVE_MIN_SPEECH_MS:
            return Step("drop")
        return Step("commit", at=self._spoke_ms / 1000, who=self._spoke(), cut=cut)

    def _spoke(self) -> str:
        """Say whose the open turn was, by how long each side was heard in it."""
        them, me = self._side_ms[LIVE_WHO_THEM], self._side_ms[LIVE_WHO_ME]
        if not them + me:
            return ""
        if me >= (them + me) * LIVE_WHO_SHARE:
            return LIVE_WHO_ME
        if them >= (them + me) * LIVE_WHO_SHARE:
            return LIVE_WHO_THEM
        return LIVE_WHO_BOTH


class _ToMono:
    """Turns a device's own format into mono 16-bit PCM at the live rate."""

    def __init__(self, rate: int, channels: int) -> None:
        self._rate = rate
        self._channels = channels
        self._state: Any = None

    def __call__(self, data: bytes) -> bytes:
        """Convert the next buffer; the resampler keeps its place between calls."""
        width = _SAMPLE_BYTES * self._channels
        data = data[: len(data) - len(data) % width]
        if not data:
            return b""
        if self._channels > 2:
            # More than stereo (a 5.1 or 7.1 output): speech is in the front
            # pair, which is all audioop's mixdown can take.
            samples = array("h")
            samples.frombytes(data)
            left = samples[0 :: self._channels].tobytes()
            right = samples[1 :: self._channels].tobytes()
            data = audioop.add(
                audioop.mul(left, _SAMPLE_BYTES, 0.5),
                audioop.mul(right, _SAMPLE_BYTES, 0.5),
                _SAMPLE_BYTES,
            )
        elif self._channels == 2:
            data = audioop.tomono(data, _SAMPLE_BYTES, 0.5, 0.5)
        if self._rate != LIVE_SAMPLE_RATE:
            data, self._state = audioop.ratecv(
                data, _SAMPLE_BYTES, 1, self._rate, LIVE_SAMPLE_RATE, self._state
            )
        return data


def mix(first: bytes, second: bytes) -> bytes:
    """Add two mono 16-bit streams sample by sample.

    Args:
        first: One stream.
        second: The other; the shorter of the two is padded with silence.

    Returns:
        Their sum, as long as the longer one, clipped at full scale.
    """
    length = max(len(first), len(second))
    first = first.ljust(length, b"\0")
    second = second.ljust(length, b"\0")
    return audioop.add(first, second, _SAMPLE_BYTES)


class _Aligner:
    """Brings the sound of several devices into one stream, by what each delivered.

    The speakers and the microphone deliver in their own rhythm. Mixed piece
    by piece as the pieces come, the shorter one would be padded with silence
    in the middle of somebody's sentence, and the stream would grow longer
    than the time that passed. So each device's sound waits here until the
    others have delivered as much. A device that delivered nothing for
    :data:`config.LIVE_DEVICE_LATE_MS` counts as silent and is not waited for:
    a loopback device gives nothing at all while nothing plays. While every
    device is silent, silence is handed on for the time that passes.
    """

    def __init__(self, devices: int, now: float) -> None:
        """Start with nothing delivered.

        Args:
            devices: How many devices are mixed.
            now: The clock (monotonic seconds) at the start.
        """
        self._waiting = [bytearray() for _ in range(devices)]
        self._last = [float("-inf")] * devices
        self._silent_since: float | None = now

    def add(self, device: int, pcm: bytes, now: float) -> None:
        """Take what one device delivered since the last look.

        Args:
            device: Its index.
            pcm: Mono 16-bit samples at the live rate; may be empty.
            now: The clock.
        """
        if pcm:
            self._waiting[device] += pcm
            self._last[device] = now

    def take(self, now: float) -> bytes:
        """Return the sound that is ready to go on.

        Args:
            now: The clock.

        Returns:
            Mixed samples, with each device's share of them (:class:`Sound`);
            empty while a device that was just delivering is waited for.
        """
        late = LIVE_DEVICE_LATE_MS / 1000
        flowing = [
            index
            for index, sound in enumerate(self._waiting)
            if sound or now - self._last[index] < late
        ]
        if not flowing:
            # Everything is silent: time still passes, from the last sound on.
            since = self._silent_since
            if since is None:
                since = min(now, max(self._last))
            self._silent_since = now
            samples = max(0, round((now - since) * LIVE_SAMPLE_RATE))
            return bytes(samples * _SAMPLE_BYTES)
        self._silent_since = None
        ready = min(len(self._waiting[index]) for index in flowing)
        ready -= ready % _SAMPLE_BYTES
        if not ready:
            return b""
        mixed = b""
        # A device that is not flowing gave silence to this stretch.
        shares = [bytes(ready)] * len(self._waiting)
        ahead = LIVE_DEVICE_AHEAD_MS * _SECOND_BYTES // 1000
        for index in flowing:
            sound = self._waiting[index]
            shares[index] = bytes(sound[:ready])
            mixed = mix(mixed, shares[index])
            del sound[:ready]
            if len(sound) > ahead:
                # This device's clock runs ahead of the others': stay with them.
                del sound[: len(sound) - ahead]
        heard = Sound(mixed)
        heard.sides = tuple(shares)
        return heard


def capture(
    stop: threading.Event,
    microphone: bool = True,
    devices: list[str] | None = None,
) -> Iterator[bytes]:
    """Yield this computer's sound as it happens: the speakers, and the microphone.

    What the default output device plays is recorded through its WASAPI
    loopback (Windows only, through the ``live`` extra), so a meeting in any
    application is heard without a virtual cable. The microphone adds the
    owner's own voice. The two are mixed into one stream (:class:`_Aligner`)
    that still says what each gave (:class:`Sound`), which is how a turn is
    known to be the owner's or the others'; while nothing plays and nobody
    speaks, silence is yielded, so time goes on. When the caller was busy for
    a while (a reconnect), what the devices delivered meanwhile comes in one
    piece; no silence is made up for it.

    Args:
        stop: Set to end the capture.
        microphone: Also listen to the default microphone.
        devices: Given, it receives the name of each device as it is opened:
            the speakers, then the microphone (if one was found).

    Yields:
        Mono 16-bit PCM at the live rate, about one chunk at a time.

    Raises:
        LiveError: If the capture library or an output device is missing.
    """
    try:
        import pyaudiowpatch as pyaudio
    except ImportError as exc:
        raise LiveError(
            "Capturing this computer's sound needs the `live` extra, on Windows: "
            "run `uv sync --extra live` (or `make sync-live`) in the app's folder. "
            "`live --from-file` works without it."
        ) from exc

    def listen(
        manager: Any, device: dict[str, Any]
    ) -> tuple[Any, deque[bytes], _ToMono]:
        heard: deque[bytes] = deque(
            maxlen=LIVE_CAPTURE_BACKLOG_SECONDS * 1000 // LIVE_FRAME_MS
        )

        def on_audio(data: bytes, *_: Any) -> tuple[None, int]:
            heard.append(data)
            return (None, pyaudio.paContinue)

        rate = int(device["defaultSampleRate"])
        stream = manager.open(
            format=pyaudio.paInt16,
            channels=device["maxInputChannels"],
            rate=rate,
            frames_per_buffer=rate * LIVE_FRAME_MS // 1000,
            input=True,
            input_device_index=device["index"],
            stream_callback=on_audio,
        )
        return stream, heard, _ToMono(rate, device["maxInputChannels"])

    with pyaudio.PyAudio() as manager:
        try:
            speakers = manager.get_default_wasapi_loopback()
            inputs = [listen(manager, speakers)]
        except (OSError, LookupError, ValueError) as exc:
            raise LiveError(
                f"Cannot listen to this computer's speakers: {exc}. Check that an "
                "output device is connected and set as the default."
            ) from exc
        logger.info("Live capture: listening to %s", speakers["name"])
        if devices is not None:
            # The library's mark for "recorded as it plays" says nothing to a user.
            devices.append(str(speakers["name"]).removesuffix(" [Loopback]"))
        if microphone:
            try:
                device = manager.get_default_wasapi_device(d_in=True)
                inputs.append(listen(manager, device))
                logger.info("Live capture: and to %s", device["name"])
                if devices is not None:
                    devices.append(str(device["name"]))
            except (OSError, LookupError, ValueError) as exc:
                # A meeting can still be followed without the owner's own voice.
                logger.warning("No microphone for the live transcript: %s", exc)
        try:
            due = time.monotonic()
            aligner = _Aligner(len(inputs), due)
            while not stop.is_set():
                due += _CHUNK_SECONDS
                now = time.monotonic()
                if due < now:
                    # The caller was busy: go on from now, without hurrying
                    # through looks at empty queues to catch up.
                    due = now
                else:
                    stop.wait(due - now)
                now = time.monotonic()
                for index, (_, heard, to_mono) in enumerate(inputs):
                    buffers = [heard.popleft() for _ in range(len(heard))]
                    aligner.add(index, to_mono(b"".join(buffers)), now)
                mixed = aligner.take(now)
                if mixed:
                    yield mixed
        finally:
            for stream, _, _ in inputs:
                with suppress(OSError):
                    stream.stop_stream()
                    stream.close()


def play_file(path: Path, stop: threading.Event) -> Iterator[bytes]:
    """Yield a recording's sound at the speed it was recorded.

    For trying the live engine on known audio, and for tests of the whole
    path: ffmpeg decodes the file and is held to real time (``-re``).

    Args:
        path: A video or audio file.
        stop: Set to end the playback early.

    Yields:
        Mono 16-bit PCM at the live rate, one chunk at a time.

    Raises:
        FfmpegMissingError: If ffmpeg is not installed.
        AudioProcessingError: If ffmpeg gives no sound for the file.
    """
    missing = audio.missing_tools()
    if missing:
        raise FfmpegMissingError(audio.missing_tools_message(missing))
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-re", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(LIVE_SAMPLE_RATE), "-f", "s16le", "-",
    ]  # fmt: skip
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError as exc:
        raise FfmpegMissingError(audio.missing_tools_message(["ffmpeg"])) from exc
    total = 0
    try:
        while not stop.is_set():
            chunk = process.stdout.read(_CHUNK_BYTES) if process.stdout else b""
            if not chunk:
                break
            total += len(chunk)
            yield chunk
    finally:
        if process.poll() is None:
            process.kill()
        errors = process.stderr.read() if process.stderr else b""
        for pipe in (process.stdout, process.stderr):
            if pipe:
                pipe.close()
        process.wait()
    if not total and not stop.is_set():
        detail = errors.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        raise AudioProcessingError(f"ffmpeg found no sound in {path.name}. {detail[0]}")


def _dbfs(rms: int) -> float | None:
    """Return a loudness in decibels below full scale; ``None`` for no sound at all."""
    return round(20 * math.log10(rms / 32768), 1) if rms > 0 else None


def _loudest(chunk: bytes) -> list[int]:
    """Return how loud a piece of sound was at its loudest, device by device.

    Args:
        chunk: Mono 16-bit samples; :class:`Sound` of several devices, or
            plain sound of one.

    Returns:
        The loudest frame's level (RMS) of each device, in the order the
        devices were opened: the speakers, then the microphone. One value
        for sound that does not say what each device gave.
    """
    peaks = []
    for side in getattr(chunk, "sides", ()) or (bytes(chunk),):
        peak = 0
        for offset in range(0, len(side) - _SAMPLE_BYTES + 1, _FRAME_BYTES):
            frame = side[offset : offset + _FRAME_BYTES]
            frame = frame[: len(frame) - len(frame) % _SAMPLE_BYTES]
            peak = max(peak, audioop.rms(frame, _SAMPLE_BYTES))
        peaks.append(peak)
    return peaks


def _levels(peaks: list[int], recording: bool = False) -> dict[str, float | None]:
    """Name each device's loudness, for a status or a sound check's progress.

    Args:
        peaks: The loudest level (RMS) of each device (see :func:`_loudest`).
        recording: The sound is a recording played in the devices' place.

    Returns:
        Decibels below full scale (``None`` for no sound at all) under
        :data:`SIDE_SPEAKERS` and, when there is a second device,
        :data:`SIDE_MICROPHONE`; under :data:`SIDE_RECORDING` for a recording.
    """
    if recording:
        return {SIDE_RECORDING: _dbfs(max(peaks, default=0))}
    sides = (SIDE_SPEAKERS, SIDE_MICROPHONE)
    return {side: _dbfs(peak) for side, peak in zip(sides, peaks, strict=False)}


def level_share(dbfs: float | None) -> float:
    """Return where a loudness lies on a bar: 0 for its empty end, 1 for full.

    Args:
        dbfs: Decibels below full scale; ``None`` for no sound at all.
    """
    if dbfs is None:
        return 0.0
    span = LIVE_LEVEL_FULL_DBFS - LIVE_LEVEL_FLOOR_DBFS
    return min(1.0, max(0.0, (dbfs - LIVE_LEVEL_FLOOR_DBFS) / span))


def level_loud(dbfs: float | None) -> bool:
    """Return True for a loudness that counts as speech, not as the room.

    Args:
        dbfs: Decibels below full scale; ``None`` for no sound at all.
    """
    return dbfs is not None and dbfs >= (_dbfs(LIVE_SILENCE_RMS) or 0.0)


# How a part of a sound check's answer is to be read: the device gave sound;
# it gave none, which is no fault by itself; something is to be put right.
CHECK_OK = "ok"
CHECK_NOTE = "note"
CHECK_PROBLEM = "problem"


def _check_parts(
    speakers: dict[str, Any], microphone: dict[str, Any] | None, asked: bool
) -> list[dict[str, str]]:
    """Say in words what a sound check found, device by device.

    What was heard comes first: a check in which the owner spoke and nothing
    played used to begin with "Nothing was heard from the speakers", in a
    warning's colours, and read as "the test does not work" (2026-12-06).

    Args:
        speakers: What the speakers gave (see :func:`check_sound`).
        microphone: What the microphone gave; ``None`` when there was none.
        asked: The microphone was to be listened to.

    Returns:
        One entry a device: its ``side`` (``speakers`` or ``microphone``), a
        ``level`` (one of the ``CHECK_`` values) and the ``message``.
    """
    name = f" ({speakers['device']})" if speakers["device"] else ""
    if speakers["heard"]:
        level, message = CHECK_OK, f"The speakers' sound arrives{name}."
    elif not speakers["peak_rms"]:
        # No fault by itself: a loopback device gives nothing at all while
        # nothing plays.
        level = CHECK_NOTE
        message = (
            f"Nothing was playing through the speakers{name} while it listened, "
            "so the call's side is not checked yet: let the call or a video play "
            "and test again. If something was playing, it plays through another "
            "output device than Windows' default one."
        )
    else:
        level = CHECK_NOTE
        message = (
            f"What came from the speakers{name} was too quiet to count as "
            "speech: let the call or a video play and test again."
        )
    parts = [{"side": "speakers", "level": level, "message": message}]
    if microphone is None:
        if asked:
            parts.append(
                {
                    "side": "microphone",
                    "level": CHECK_PROBLEM,
                    "message": "No microphone was found: your own voice would "
                    "not be in the transcript, and nothing would say who spoke.",
                }
            )
    else:
        name = f" ({microphone['device']})" if microphone["device"] else ""
        if microphone["heard"]:
            level, message = CHECK_OK, f"The microphone hears you{name}."
        else:
            level = CHECK_PROBLEM
            message = (
                f"The microphone{name} gave nothing loud enough to count as "
                "speech: say something while it checks. If you were speaking, it "
                "is muted, or Windows' default microphone is not the one you "
                "speak into."
            )
        parts.append({"side": "microphone", "level": level, "message": message})
    # Stable: among devices that fared alike the speakers stay first.
    return sorted(parts, key=lambda part: part["level"] != CHECK_OK)


def check_sound(
    seconds: float = LIVE_CHECK_SECONDS,
    microphone: bool = True,
    chunks: Iterator[bytes] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Listen to the speakers and the microphone for a moment and say what came.

    For the commonest way a live transcript goes wrong, which is silently:
    the call plays through another output device than the default one, or
    the microphone is muted or is not the one in use. Nothing is sent
    anywhere and no sound is kept.

    Args:
        seconds: How long to listen.
        microphone: Also listen to the microphone.
        chunks: The sound, instead of this computer's devices (for tests).
        on_progress: Called after each piece of sound with ``left`` (the
            seconds it still listens) and ``levels`` (how loud each device
            was in that piece; see :func:`_levels`), for whoever shows the
            check while it runs.

    Returns:
        ``seconds`` listened; ``speakers`` and ``microphone`` (``None`` when
        it was not listened to, or none was found), each with its ``device``
        name, ``heard`` (it gave sound loud enough, for long enough, to count
        as speech), ``loud_seconds``, ``peak_rms`` and ``peak_dbfs``;
        ``silence_rms``, the loudness a frame must reach; ``parts``, the same
        in words, device by device, what was heard first (each with its
        ``side``, a ``level`` of ``ok``, ``note`` or ``problem``, and a
        ``message``); and ``message``, those sentences in one.

    Raises:
        LiveError: If the capture library or an output device is missing.
    """
    stop = threading.Event()
    names: list[str] = []
    source = capture(stop, microphone, names) if chunks is None else chunks
    rest: list[bytes] = []
    peaks: list[int] = []
    loud: list[int] = []
    heard = 0
    try:
        for chunk in source:
            sides = getattr(chunk, "sides", ()) or (bytes(chunk),)
            for index, side in enumerate(sides):
                if index == len(rest):
                    rest.append(b"")
                    peaks.append(0)
                    loud.append(0)
                sound = rest[index] + side
                whole = len(sound) - len(sound) % _FRAME_BYTES
                for offset in range(0, whole, _FRAME_BYTES):
                    level = audioop.rms(
                        sound[offset : offset + _FRAME_BYTES], _SAMPLE_BYTES
                    )
                    peaks[index] = max(peaks[index], level)
                    loud[index] += level >= LIVE_SILENCE_RMS
                rest[index] = sound[whole:]
            heard += len(chunk)
            if on_progress:
                left = max(0.0, seconds - heard / _SECOND_BYTES)
                on_progress(
                    {"left": round(left, 1), "levels": _levels(_loudest(chunk))}
                )
            if heard >= seconds * _SECOND_BYTES:
                break
    finally:
        stop.set()
        close = getattr(source, "close", None)
        if close:
            with suppress(RuntimeError, ValueError, OSError):
                close()

    def side_of(index: int) -> dict[str, Any] | None:
        if index >= len(peaks):
            return None
        return {
            "device": names[index] if index < len(names) else "",
            "heard": loud[index] * LIVE_FRAME_MS >= LIVE_MIN_SPEECH_MS,
            "loud_seconds": round(loud[index] * LIVE_FRAME_MS / 1000, 1),
            "peak_rms": peaks[index],
            "peak_dbfs": _dbfs(peaks[index]),
        }

    nothing = {
        "device": "",
        "heard": False,
        "loud_seconds": 0.0,
        "peak_rms": 0,
        "peak_dbfs": None,
    }
    speakers = side_of(0) or nothing
    own = side_of(1) if microphone else None
    parts = _check_parts(speakers, own, microphone)
    return {
        "seconds": round(heard / _SECOND_BYTES, 1),
        "speakers": speakers,
        "microphone": own,
        "silence_rms": LIVE_SILENCE_RMS,
        "parts": parts,
        "message": " ".join(part["message"] for part in parts),
    }


# The sound check the page started: its process and the moment it was started
# (under "process" and "since"); empty when there is none.
_check: dict[str, Any] = {}
_NO_CHECK_ANSWER = (
    "The sound check gave no answer; try `live --check` on the command line to see why."
)


def write_check(said: dict[str, Any], sure: bool = False) -> None:
    """Say how a sound check stands, or what it found, for whoever shows it.

    Args:
        said: While it listens, what :func:`check_sound` gives its
            ``on_progress``; at the end the command's answer, with a
            ``status``.
        sure: Try again when a reader holds the file open this instant (the
            answer has no next write; the progress has).
    """
    _write_state(LIVE_CHECK_FILENAME, said, sure)


def read_check() -> dict[str, Any] | None:
    """Return what the sound check last said about itself (see :func:`write_check`)."""
    return _read_state(LIVE_CHECK_FILENAME)


def start_check(microphone: bool = True) -> str | None:
    """Start the sound check as a command of its own, without waiting for it.

    What "Test the sound" on the page does. A command of its own because the
    capture library is native code: a fault in it must not take the page down
    with it. Not waited for, so that the page can show the levels while the
    check listens (:func:`read_check`) and take its answer when there is one
    (:func:`check_answer`).

    Args:
        microphone: Also listen to the microphone.

    Returns:
        ``None`` once the check is on its way; otherwise why it is not.
    """
    _remove(_state_file(LIVE_CHECK_FILENAME))
    command = [sys.executable, str(BASE_DIR / "cli.py"), "live", "--check"]
    if not microphone:
        command.append("--no-microphone")
    try:
        process = subprocess.Popen(
            command,
            cwd=BASE_DIR,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        logger.warning("The sound check could not be started: %s", type(exc).__name__)
        return "The sound check could not be started."
    _check.update(process=process, since=time.monotonic())
    return None


def check_answer() -> dict[str, Any] | None:
    """Return the answer of the sound check that :func:`start_check` started.

    Returns:
        ``None`` while it still listens. Then the answer of ``cli.py live
        --check``: ``status`` ``checked`` with what :func:`check_sound`
        returns, or ``failed`` with a ``message``, also for a check that
        ended, or took too long, without an answer.
    """
    said = read_check() or {}
    process = _check.get("process")
    if not said.get("status") and process is not None:
        if process.poll() is None:
            waited = time.monotonic() - _check["since"]
            if waited < LIVE_CHECK_SECONDS + LIVE_CHECK_START_SECONDS:
                return None
            with suppress(OSError):
                process.kill()
        else:
            # It may have answered between the two looks.
            said = read_check() or {}
    _check.clear()
    if said.get("status"):
        return said
    logger.warning("The sound check gave no answer")
    return {"status": STATE_FAILED, "message": _NO_CHECK_ANSWER}


class Connection(Protocol):
    """What a live session needs of its WebSocket."""

    def send(self, message: str) -> None:
        """Send one text message."""

    def recv(self, timeout: float | None = None) -> str | bytes:
        """Wait for the next message; ``TimeoutError`` when none came in time."""

    def close(self) -> None:
        """Close the connection."""


Connect = Callable[[str, dict[str, str]], Connection]


def _connect(url: str, headers: dict[str, str]) -> Connection:
    """Open the WebSocket to OpenAI."""
    return _websocket_connect(
        url,
        additional_headers=headers,
        open_timeout=LIVE_CONNECT_TIMEOUT_SECONDS,
        close_timeout=LIVE_CLOSE_TIMEOUT_SECONDS,
        max_size=None,
    )


def session_update(
    languages: tuple[str, ...] = (),
    keywords: tuple[str, ...] = (),
    prompt: str = "",
    delay: str = "",
) -> dict[str, Any]:
    """Build the message that turns a fresh session into a live transcription.

    Turn detection is switched off (a fresh session has server-side detection
    on, which the live model does not support): the app commits the turns.

    Args:
        languages: Codes of the languages expected (``("sr", "en")``).
        keywords: Names and terms the model should recognise.
        prompt: A sentence about the setting.
        delay: One of :data:`config.LIVE_DELAYS`; empty leaves the default.

    Returns:
        The ``session.update`` event, ready to be sent as JSON.
    """
    transcription: dict[str, Any] = {"model": LIVE_MODEL}
    if languages:
        transcription["languages"] = list(languages)
    if keywords:
        transcription["keywords"] = list(keywords)
    if prompt:
        transcription["prompt"] = prompt
    if delay:
        transcription["delay"] = delay
    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": LIVE_SAMPLE_RATE},
                    "transcription": transcription,
                    "turn_detection": None,
                }
            },
        },
    }


def _event_error(event: dict[str, Any]) -> AppError:
    """Turn an ``error`` event into the app's error for it."""
    error = event.get("error") or {}
    code = error.get("code") or error.get("type") or ""
    if code == "invalid_api_key":
        return OpenAIAccountError(
            "OpenAI rejected the API key — check OPENAI_API_KEY in .env or the "
            "key on the Settings tab."
        )
    if code == "billing_not_active":
        return OpenAIAccountError(
            f"OpenAI billing is not active for this account — see {_BILLING_URL}."
        )
    if code in _ACCOUNT_CODES:
        return OpenAIAccountError(
            f"OpenAI credit exhausted — add credit at {_BILLING_URL}."
        )
    return LiveError(f"OpenAI refused the live session: {error.get('message') or code}")


class _Session:
    """One open transcription session: a socket and the thread that reads it."""

    def __init__(
        self, connection: Connection, on_event: Callable[[dict[str, Any]], None]
    ) -> None:
        self.opened = time.monotonic()
        self.lost = threading.Event()
        self._connection = connection
        self._on_event = on_event
        self._closing = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def send(self, payload: dict[str, Any]) -> None:
        """Send one event; a dead socket only marks the session as lost."""
        try:
            self._connection.send(json.dumps(payload))
        except (ConnectionClosed, OSError):
            self.lost.set()

    def close(self) -> None:
        """Close the socket and wait for the reader to notice."""
        self._closing.set()
        with suppress(ConnectionClosed, OSError):
            self._connection.close()
        self._reader.join(timeout=5)

    def _read(self) -> None:
        """Pass every event on until the socket closes."""
        while not self._closing.is_set():
            try:
                raw = self._connection.recv(timeout=0.5)
            except TimeoutError:
                continue
            except (ConnectionClosed, OSError):
                if not self._closing.is_set():
                    self.lost.set()
                return
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            try:
                self._on_event(event)
            except Exception:
                # This thread is the only one that reads the session: were it
                # to end on one event, sound would still be sent (and paid
                # for) while no text was ever written again.
                logger.exception("A live session event could not be handled")


def _open_session(
    api_key: str,
    update: dict[str, Any],
    on_event: Callable[[dict[str, Any]], None],
    connect: Connect,
) -> _Session:
    """Connect, configure the session, and start reading its events.

    Raises:
        OpenAIAccountError: If OpenAI refuses the key or the account.
        LiveError: If OpenAI cannot be reached or refuses the settings.
    """
    try:
        connection = connect(LIVE_WS_URL, {"Authorization": f"Bearer {api_key}"})
    except InvalidStatus as exc:
        status = exc.response.status_code
        if status == 401:
            raise _event_error({"error": {"code": "invalid_api_key"}}) from None
        raise LiveError(
            f"OpenAI refused the live session (HTTP {status}). With 429 the "
            f"account may be out of credit — see {_BILLING_URL}."
        ) from None
    except (InvalidHandshake, OSError, TimeoutError) as exc:
        raise LiveError(
            "Cannot reach OpenAI — check the internet connection. "
            f"({type(exc).__name__})"
        ) from None
    try:
        connection.send(json.dumps(update))
        deadline = time.monotonic() + LIVE_CONNECT_TIMEOUT_SECONDS
        while True:
            wait = deadline - time.monotonic()
            if wait <= 0:
                raise LiveError("OpenAI did not confirm the live session in time.")
            try:
                event = json.loads(connection.recv(timeout=wait))
            except TimeoutError:
                continue
            if event.get("type") == "error":
                raise _event_error(event)
            if event.get("type") == "session.updated":
                break
    except (ConnectionClosed, OSError, ValueError) as exc:
        with suppress(ConnectionClosed, OSError):
            connection.close()
        raise LiveError(
            f"The connection to OpenAI closed while the live session was being "
            f"set up. ({type(exc).__name__})"
        ) from None
    except AppError:
        with suppress(ConnectionClosed, OSError):
            connection.close()
        raise
    return _Session(connection, on_event)


def format_clock(seconds: float) -> str:
    """Format a moment of the session as the app writes times: ``M:SS``.

    Args:
        seconds: Seconds from the session's start.

    Returns:
        ``M:SS``, or ``H:MM:SS`` from the first hour on.
    """
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


@dataclass
class _Turn:
    """A committed turn that waits for its text.

    ``at`` and ``ended``: when its speech began and ended, in seconds from the
    session's start; ``committed``: the clock's moment its text was asked for;
    ``who``: who spoke in it (a key of :data:`config.LIVE_WHO_LABELS`, or
    empty when that is not known); ``cut``: it ended by its length, not by a
    pause (``Step.cut``).
    """

    at: float
    ended: float
    committed: float
    text: str | None = None
    lost: bool = False
    failed: bool = False
    who: str = ""
    cut: bool = False


# Where a sentence ends: its mark, and what may close it after the mark.
_SENTENCE_MARKS = ".?!…"
_SENTENCE_CLOSERS = "\"'”’»)]"
_SENTENCE_OPENERS = "\"'“‘«(["
_SENTENCE_GAP = re.compile(
    rf"[{re.escape(_SENTENCE_MARKS)}]+[{re.escape(_SENTENCE_CLOSERS)}]*\s+"
)


def _abbreviated(before: str) -> bool:
    """Say whether the full stop a text ends with belongs to an abbreviation.

    Args:
        before: The text up to and including the mark.
    """
    if not before.endswith(".") or before.endswith(".."):
        return False
    words = before[:-1].split()
    word = words[-1] if words else ""
    return (
        "." in word
        or (len(word) == 1 and word.isalpha())
        or word.lower() in LIVE_SENTENCE_ABBREVIATIONS
    )


def ends_sentence(text: str) -> bool:
    """Say whether a text ends where a sentence does.

    Args:
        text: A paragraph, or the part of one written so far.

    Returns:
        True when it ends in a full stop, a question or an exclamation mark
        (closing quotes or brackets after it allowed) that is no
        abbreviation's.
    """
    body = text.rstrip().rstrip(_SENTENCE_CLOSERS)
    return bool(body) and body[-1] in _SENTENCE_MARKS and not _abbreviated(body)


def sentence_break(text: str) -> int:
    """Find where the second sentence of a text begins.

    Args:
        text: What was said in one turn.

    Returns:
        The index of the first sentence's successor: after a mark that ends
        a sentence and the space behind it, where a capital letter or an
        opening quote follows. 0 when the text holds no such place (one
        sentence, or part of one).
    """
    for found in _SENTENCE_GAP.finditer(text):
        after = text[found.end() : found.end() + 1]
        if not (after.isupper() or (after and after in _SENTENCE_OPENERS)):
            continue
        marks = found.group().rstrip().rstrip(_SENTENCE_CLOSERS)
        if _abbreviated(text[: found.start() + len(marks)]):
            continue
        return found.end()
    return 0


class LiveTranscript:
    """The text of a session: final paragraphs in a file, and the unfinished tail.

    Events arrive on the session's reader thread and turns start on the main
    one, so every method takes the lock. Paragraphs are written in the order
    their turns were committed, whatever order their texts arrive in. Every
    committed turn ends as its paragraph or as a ``⚠️`` line that says its
    speech is missing: none disappears without a word.

    A turn of a word or two does not stand alone when its neighbour is close
    (:data:`config.LIVE_JOIN_WORDS`, :data:`config.LIVE_JOIN_GAP_SECONDS`): it
    continues the paragraph before it, or the next turn continues it. So the
    blank line that parts two paragraphs is written ahead of the second one,
    not after the first, and the file is only ever added to.

    A turn that ended by its length, not by a pause, is not the end of its
    paragraph either: the next turn of the same side continues it when its
    speech began before the pause that is set had passed (``pause``). A
    paragraph that goes on like that ends where a sentence does once it is
    :data:`config.LIVE_PARAGRAPH_SOFT_SECONDS` long, inside a turn's text if
    need be, and at :data:`config.LIVE_PARAGRAPH_MAX_SECONDS` wherever a
    turn ends. The words are the model's own, capitals included: a turn's
    first word is written with a capital also where the sentence goes on.

    A turn whose speaker is known begins with that side's label after its
    time (``(0:12) Me: …``, :data:`config.LIVE_WHO_LABELS`), and continues
    only a paragraph of the same side: a "Yes." is not put into the mouth of
    whoever asked.

    A line that is not speech (a moment somebody marked, a pause of the
    session) is written in its place among the paragraphs: after every turn
    that began before it, so it waits for a text that is still on its way.

    Attributes:
        path: The file the paragraphs are appended to.
        paragraphs: How many paragraphs of speech have been written (the
            ``⚠️`` lines are not counted, nor is a turn that continued a
            paragraph).
        last: The paragraph or line written last, as it stands (empty before
            the first).
        spoke_until: When the speech heard last ended, in seconds from the
            session's start (0.0 before the first). A turn counts once it
            is settled, whether it got its text or never did; one that
            OpenAI answered with no words at all was a noise, not speech.
        pause: The quiet that ends a paragraph, in seconds, as the session
            cuts by it now: a turn that was cut by its length continues its
            paragraph only when the next one began sooner than this.
    """

    def __init__(
        self,
        path: Path,
        on_paragraph: Callable[[str], None] | None = None,
        pause: float = LIVE_PAUSE_MS / 1000,
    ) -> None:
        """Create the file, empty.

        Args:
            path: Where the transcript goes; its folder is created.
            on_paragraph: Called with each turn's text as it is written,
                with the moment it was said (also when the file continues
                the paragraph before it instead of starting one).
            pause: The quiet that ends a paragraph, in seconds (see
                ``pause`` of the class).
        """
        self.path = path
        self.paragraphs = 0
        self.last = ""
        self.spoke_until = 0.0
        self.pause = pause
        self._on_paragraph = on_paragraph
        self._lock = threading.RLock()
        # Turns begun and not yet answered with "committed": when the speech
        # of each began and, once the turn is closed, ended, who spoke, and
        # whether it ended by its length.
        self._starts: deque[tuple[float, float, str, bool]] = deque()
        self._turns: dict[str, _Turn] = {}
        self._partial: dict[str, str] = {}
        # Turns the others stopped waiting for, by item id: when each began,
        # and who spoke.
        self._given_up: dict[str, tuple[float, str]] = {}
        # Lines the file would not take (a full disk, a lock): tried again.
        self._unwritten: list[str] = []
        self._write_failed = False
        self._begun = False
        self._ended = False
        # The paragraph written last, while a turn may still continue it: when
        # its speech ended (None: nothing to continue, the last line was a
        # note or a text that came out of order), and whether all of it so
        # far is turns of a word or two, and whose it is.
        self._open_end: float | None = None
        self._open_short = False
        self._open_who = ""
        # And when that paragraph's speech began, and whether the turn written
        # into it last ended by its length (its speaker had not stopped).
        self._open_began = 0.0
        self._open_cut = False
        # Marks and pauses that wait for a turn begun before them: when each
        # was made, and its line.
        self._notes: list[tuple[float, str]] = []
        # Settings on the page, else SERBIAN_LATIN.
        self._to_latin = db.preference_on(
            PREFERENCE_SERBIAN_LATIN, get_settings().serbian_latin
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    def turn_started(self, at: float) -> None:
        """Note that a turn began ``at`` seconds into the session."""
        with self._lock:
            self._starts.append((at, at, "", False))

    def turn_ended(self, at: float, who: str = "", cut: bool = False) -> None:
        """Note when the speech of the turn begun last ended, and who spoke.

        Args:
            at: Seconds from the session's start.
            who: A key of :data:`config.LIVE_WHO_LABELS`, or empty when the
                speaker is not known.
            cut: The turn ended by its length, not by a pause
                (``Step.cut``): its paragraph is not over if the same side
                goes on at once.
        """
        with self._lock:
            if self._starts:
                self._starts[-1] = (self._starts[-1][0], at, who, cut)

    def turn_dropped(self) -> None:
        """Forget the turn that was started last and will not be committed."""
        with self._lock:
            if self._starts:
                self._starts.pop()
            for item_id in [i for i in self._partial if i not in self._turns]:
                del self._partial[item_id]
            self._write_notes()

    def commit_refused(self) -> None:
        """Forget the oldest turn whose commit OpenAI refused as empty.

        No ``committed`` event follows such a commit, so its start would stay
        at the head of the queue and give its time to the next turn.
        """
        with self._lock:
            if self._starts:
                self._starts.popleft()
            self._write_notes()

    def mark(self, at: float, words: str = "") -> None:
        """Mark a moment of the session, with a few words beside it or none.

        Args:
            at: Seconds from the session's start.
            words: What to put beside the mark; cut to
                :data:`config.LIVE_MARK_MAX_CHARS`.
        """
        words = " ".join(words.split())[:LIVE_MARK_MAX_CHARS].strip()
        said = f"Marked: {words}" if words else "Marked."
        self._note(at, f"{_MARK_SIGN} ({format_clock(at)}) {said}")

    def paused(self, at: float) -> None:
        """Say where the session stopped listening for a while."""
        self._note(
            at,
            f"{_PAUSED_SIGN} ({format_clock(at)}) Paused: what is said from "
            "here on is not transcribed.",
        )

    def resumed(self, at: float) -> None:
        """Say where the session went on listening after a pause."""
        self._note(at, f"{_RESUMED_SIGN} ({format_clock(at)}) Listening again.")

    def _note(self, at: float, line: str) -> None:
        """Take a line that is not speech; it is written once its place is known."""
        with self._lock:
            self._notes.append((at, line))
            self._write_ready()

    def handle(self, event: dict[str, Any]) -> None:
        """Take one event of the session.

        Args:
            event: A server event; kinds this class does not know are ignored.
        """
        kind = event.get("type")
        item_id = event.get("item_id") or ""
        with self._lock:
            if kind == "input_audio_buffer.committed":
                at, ended, who, cut = (
                    self._starts.popleft() if self._starts else (0.0, 0.0, "", False)
                )
                self._turns[item_id] = _Turn(
                    at=at, ended=ended, committed=time.monotonic(), who=who, cut=cut
                )
            elif kind == "conversation.item.input_audio_transcription.delta":
                self._partial[item_id] = self._partial.get(item_id, "") + (
                    event.get("delta") or ""
                )
            elif kind == "conversation.item.input_audio_transcription.completed":
                self._partial.pop(item_id, None)
                text = event.get("transcript") or ""
                if item_id in self._turns:
                    self._turns[item_id].text = text
                elif item_id in self._given_up:
                    # Late, after the others went ahead: still written, with
                    # the time it was said, rather than thrown away.
                    at, who = self._given_up.pop(item_id)
                    if text.strip():
                        self.spoke_until = max(self.spoke_until, at)
                        self._append(f"{self._moment(at, who)}{text.strip()}")
            elif kind == "conversation.item.input_audio_transcription.failed":
                self._partial.pop(item_id, None)
                logger.warning("Live turn %s could not be transcribed", item_id)
                if item_id in self._turns:
                    self._turns[item_id].lost = True
                    self._turns[item_id].failed = True
                elif item_id in self._given_up:
                    at, _ = self._given_up.pop(item_id)
                    self._append(self._missing(at, True), True)
            else:
                return
            self._write_ready()

    def tick(self) -> None:
        """Write what is ready; go on without a turn that kept the others waiting."""
        with self._lock:
            self._flush()
            self._write_ready()

    def connection_lost(self, at: float, mark: bool = True) -> None:
        """Give up what a lost connection was still to answer, and mark the place.

        Turns already committed there will get no text; they are given up and
        the unfinished tail is cleared.

        Args:
            at: Seconds from the session's start.
            mark: Write the line that says so (once per outage, not for every
                try that failed during it).
        """
        with self._lock:
            for turn in self._turns.values():
                turn.lost = turn.lost or turn.text is None
            self._starts.clear()
            self._partial.clear()
            self._write_ready()
            if mark:
                self._append(
                    f"⚠️ ({format_clock(at)}) The connection to OpenAI was lost "
                    "here; some speech around this moment may be missing.",
                    note=True,
                )

    def settle(self) -> None:
        """End of the session: write what has its text, and say what never got one.

        A turn still without its text does not hold back the finished ones
        behind it any longer (they would be lost with the session), and it
        leaves a line instead of nothing.
        """
        with self._lock:
            for at, _ in self._given_up.values():
                self._append(self._missing(at), note=True)
            self._given_up.clear()
            for turn in self._turns.values():
                self._write_notes(until=turn.at)
                text = (turn.text or "").strip()
                if text or turn.text is None or turn.failed:
                    self.spoke_until = max(self.spoke_until, turn.ended)
                if text:
                    self._say(turn, text)
                elif turn.failed or not turn.lost:
                    self._append(self._missing(turn.at, turn.failed), note=True)
            self._turns.clear()
            for at, *_ in self._starts:
                self._write_notes(until=at)
                self._append(self._missing(at), note=True)
            self._starts.clear()
            self._partial.clear()
            self._write_notes(until=math.inf)
            if self._begun and not self._ended:
                # The file ends with the end of its last line.
                self._ended = True
                self._unwritten.append("\n")
            self._flush()
            if self._unwritten:
                logger.error(
                    "%d lines of the live transcript could not be written to %s",
                    len(self._unwritten),
                    self.path,
                )

    @staticmethod
    def _missing(at: float, failed: bool = False) -> str:
        """Word the line that stands for a turn whose text never came."""
        why = (
            "OpenAI could not transcribe the speech at this moment."
            if failed
            else "No text came back for the speech at this moment."
        )
        return f"⚠️ ({format_clock(at)}) {why}"

    @property
    def unsettled(self) -> int:
        """Turns that were committed (or started) and still have no text."""
        with self._lock:
            return len(self._turns) + len(self._starts)

    @property
    def tail(self) -> str:
        """The words heard so far of turns that are not final yet."""
        with self._lock:
            return " ".join(text.strip() for text in self._partial.values()).strip()

    def _write_ready(self) -> None:
        """Write what is ready: the turns that have their text, and the notes."""
        self._write_turns()
        self._write_notes()

    def _write_notes(self, until: float | None = None) -> None:
        """Write the marks and pauses whose place among the paragraphs is known.

        Args:
            until: Given, the notes made up to that moment are written
                whatever still waits (the end of the session; the turn that
                began then is the next to be written). Else a note waits
                while a turn that began before it has not been written.
        """
        while self._notes:
            at = self._notes[0][0]
            if until is None:
                waits = [turn.at for turn in self._turns.values()]
                waits += [start[0] for start in self._starts]
                if any(began < at for began in waits):
                    return
            elif at > until:
                return
            self._append(self._notes.pop(0)[1], note=True)

    def _write_turns(self) -> None:
        """Write the turns at the head of the queue that have their text."""
        now = time.monotonic()
        for item_id in list(self._turns):
            turn = self._turns[item_id]
            # What was marked before this turn began comes before it, also
            # when its own text is there already.
            self._write_notes(until=turn.at)
            waited = now - turn.committed
            if turn.text is None and not turn.lost and waited < LIVE_ORDER_WAIT_SECONDS:
                return
            del self._turns[item_id]
            if turn.text is None or turn.failed or turn.text.strip():
                # Speech, also when its text never came: only an answer
                # without a word says that nobody spoke.
                self.spoke_until = max(self.spoke_until, turn.ended)
            if turn.text is None and not turn.lost:
                # The others go ahead. Its text is still written if it comes
                # late; the end of the session says so if it never does.
                logger.warning("Live turn %s got no text in %.0f s", item_id, waited)
                self._given_up[item_id] = (turn.at, turn.who)
                continue
            text = (turn.text or "").strip()
            if text:
                self._say(turn, text)
            elif turn.failed:
                self._append(self._missing(turn.at, failed=True), note=True)

    def _say(self, turn: _Turn, text: str) -> None:
        """Write a turn's text: a paragraph of its own, or more of the one before.

        It continues the paragraph written last when it began soon after that
        one's speech ended and either of the two is a word or two long: this
        turn (an "Okay." after what somebody said), or all of that paragraph
        so far (an "Okay," before what somebody goes on to say). It also
        continues that paragraph when the turn written last ended by its
        length and this one began before the pause that is set had passed:
        the speaker never stopped (:meth:`_go_on`). Turns of different sides
        are never joined.
        """
        short = len(text.split()) <= LIVE_JOIN_WORDS
        same = self._open_end is not None and turn.who == self._open_who
        gap = turn.at - self._open_end if self._open_end is not None else 0.0
        moment = self._moment(turn.at, turn.who)
        began = self._open_began
        if same and gap <= LIVE_JOIN_GAP_SECONDS and (short or self._open_short):
            self._append(text, joined=moment)
            self._open_short = self._open_short and short
        elif same and self._open_cut and gap < self.pause:
            began = self._go_on(turn, text, moment)
            self._open_short = False
        else:
            self._append(f"{moment}{text}")
            self._open_short = short
            began = turn.at
        self._open_end = turn.ended
        self._open_who = turn.who
        self._open_began = began
        self._open_cut = turn.cut

    def _go_on(self, turn: _Turn, text: str, moment: str) -> float:
        """Write a turn whose speaker had not stopped since the one before.

        It continues the paragraph, until that is
        :data:`config.LIVE_PARAGRAPH_SOFT_SECONDS` long: from then on the
        paragraph ends where a sentence does, which is before this turn when
        the text so far ends one, else at the first such place inside this
        turn's text (the rest begins the next paragraph, at a moment reckoned
        from how far into the text it stands). A paragraph that is
        :data:`config.LIVE_PARAGRAPH_MAX_SECONDS` long ends before this turn
        whatever its last words are.

        Args:
            turn: The turn.
            text: What was said in it.
            moment: What the turn's own paragraph would begin with.

        Returns:
            When the speech of the paragraph that is open afterwards began.
        """
        age = turn.at - self._open_began
        long_enough = age >= LIVE_PARAGRAPH_SOFT_SECONDS
        if age >= LIVE_PARAGRAPH_MAX_SECONDS or (
            long_enough and ends_sentence(self.last)
        ):
            self._append(f"{moment}{text}")
            return turn.at
        began = self._open_began
        rest = sentence_break(text) if long_enough else 0
        if not rest:
            self._append(text, joined=moment)
            return began
        self._append(text[:rest].rstrip(), joined=moment)
        at = turn.at + (turn.ended - turn.at) * rest / len(text)
        self._append(f"{self._moment(at, turn.who)}{text[rest:]}")
        return at

    @staticmethod
    def _moment(at: float, who: str) -> str:
        """Word what a turn's text begins with: its time and, if known, its side."""
        label = LIVE_WHO_LABELS.get(who)
        return f"({format_clock(at)}) {label}: " if label else f"({format_clock(at)}) "

    def _append(self, line: str, note: bool = False, joined: str = "") -> None:
        """Add to the file: a paragraph of speech, more of the last one, or a note.

        Args:
            line: The line.
            note: It stands for missing speech and is not counted as a
                paragraph, so a session with notes only still counts as one
                in which nothing was said.
            joined: Given, the line continues the paragraph written last, on
                its line: the moment it was said and by whom, as ``"(M:SS) "``
                or ``"(M:SS) Me: "``. The file does not get it; the listener
                does, who hears turn by turn.
        """
        if self._to_latin:
            line = serbian.to_latin_if_serbian(line)
        if joined:
            self._unwritten.append(f" {line}")
        else:
            self._unwritten.append(f"\n\n{line}" if self._begun else line)
        self._begun = True
        # Whoever wrote this says so if a turn may continue it (`_say`).
        self._open_end = None
        self._flush()
        if not note and not joined:
            self.paragraphs += 1
        self.last = f"{self.last} {line}" if joined else line
        if self._on_paragraph:
            try:
                self._on_paragraph(f"{joined}{line}")
            except Exception:
                # Whoever listens (the command's standard error) is closed or
                # full. The file is what counts: go on without the listener.
                logger.exception("The live transcript's listener failed")
                self._on_paragraph = None

    def _flush(self) -> None:
        """Write the lines that wait; what the file refuses waits for the next try."""
        if not self._unwritten:
            return
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write("".join(self._unwritten))
        except OSError as exc:
            if not self._write_failed:
                logger.error(
                    "Could not write to %s (%s); the text is kept and tried again",
                    self.path,
                    exc,
                )
            self._write_failed = True
            return
        self._write_failed = False
        self._unwritten.clear()


@dataclass(frozen=True)
class LiveRequest:
    """What one live session was asked to do.

    Attributes:
        api_key: The OpenAI key.
        source: :data:`config.LIVE_SOURCE_CAPTURE` or
            :data:`config.LIVE_SOURCE_FILE`.
        transcript: The file the text is appended to.
        recording: The file to play, for the file source.
        languages: Language codes expected in the speech; empty for any.
        keywords: Names and terms the model should recognise.
        prompt: A sentence about the setting.
        delay: One of :data:`config.LIVE_DELAYS`.
        microphone: Also listen to the microphone (capture source).
        max_minutes: The session stops by itself after this long.
        who: Mark each paragraph with who spoke, the microphone's side or the
            speakers' (only a capture with the microphone can tell).
        quiet_stop_minutes: The session ends by itself once nothing has been
            said for this long (capture source only); 0 for never.
        paragraph_pause: Seconds of quiet that end a paragraph.
    """

    # Out of repr(): a request printed into a log or an error must not show it.
    api_key: str = field(repr=False)
    source: str
    transcript: Path
    recording: Path | None = None
    languages: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    prompt: str = ""
    delay: str = ""
    microphone: bool = True
    max_minutes: float = 0.0
    who: bool = True
    quiet_stop_minutes: float = 0.0
    paragraph_pause: float = LIVE_PAUSE_MS / 1000


@dataclass
class LiveResult:
    """How a live session ended.

    Attributes:
        state: :data:`STATE_DONE` (its source ended), :data:`STATE_STOPPED`
            (it was told to stop, reached its longest time, or heard no
            speech for the minutes it was given) or :data:`STATE_FAILED`.
        transcript: The file with the text; empty when nothing was said (no
            file is left then).
        source: Where the sound came from.
        started_at: Local time the session began, ``YYYY-MM-DD HH:MM:SS``.
        seconds: How long the session ran.
        seconds_sent: Sound sent to OpenAI (what is paid for).
        paragraphs: Paragraphs written.
        cost_usd: The sent sound at the model's price; an estimate.
        message: Why it stopped or failed, when there is something to say.
        paragraph_pause: Seconds of quiet that ended a paragraph when the
            session ended (it can be changed while a session runs).
    """

    state: str
    transcript: str
    source: str
    started_at: str
    seconds: float = 0.0
    seconds_sent: float = 0.0
    paragraphs: int = 0
    cost_usd: float = 0.0
    message: str = ""
    paragraph_pause: float = 0.0


@dataclass(frozen=True)
class ChosenSettings:
    """What a live transcript starts with unless it is told otherwise.

    Attributes:
        languages: The language codes expected; empty for any language.
        delay: The model's delay, one of :data:`config.LIVE_DELAYS`.
        who: Mark each paragraph with who spoke.
        quiet_stop_minutes: End the session after this many minutes without
            speech; 0 for never.
        window: Show the small window with Stop while the session runs.
        paragraph_pause: Seconds of quiet that end a paragraph.
        keywords: Names and terms the model should recognise.
        window_mark: The small window has a Mark button (off unless it is
            switched on in Settings).
        window_private: Windows leaves the small window out of screenshots
            and screen sharing (on unless it is switched off in Settings).
        window_hotkey: The shortcut that hides and shows the small window,
            as :func:`hotkey.parse` reads it; empty for none.
        window_stay: The small window comes up with the app and stands there
            with Start while no session runs (on unless it is switched off
            in Settings).
    """

    languages: tuple[str, ...]
    delay: str
    who: bool
    quiet_stop_minutes: float
    window: bool
    paragraph_pause: float
    keywords: tuple[str, ...] = ()
    window_mark: bool = False
    window_private: bool = True
    window_hotkey: str = ""
    window_stay: bool = True


def paragraph_pause(text: str | float | None) -> float | None:
    """Read the pause that ends a paragraph as it is stored or typed.

    Args:
        text: Seconds, as a number or its text; ``None`` when there is none.

    Returns:
        The seconds; ``None`` when that is no number the app takes
        (:data:`config.LIVE_PARAGRAPH_PAUSE_MIN` to
        :data:`config.LIVE_PARAGRAPH_PAUSE_MAX`).
    """
    try:
        seconds = float(text) if text is not None else -1.0
    except ValueError:
        return None
    if not LIVE_PARAGRAPH_PAUSE_MIN <= seconds <= LIVE_PARAGRAPH_PAUSE_MAX:
        return None
    return seconds


def typed_keywords(text: str) -> tuple[str, ...]:
    """Read names and terms as they are typed into Settings or stored.

    A new line or a semicolon between two of them is a way of typing, not a
    mistake, and a name written twice is given to the model once.

    Args:
        text: The names and terms, separated by commas.

    Returns:
        Them in order, trimmed, each once (capitals aside).
    """
    names: list[str] = []
    seen: set[str] = set()
    for name in split_list(re.sub(r"[;\r\n]", ",", text)):
        if name.casefold() not in seen:
            seen.add(name.casefold())
            names.append(name)
    return tuple(names)


def quiet_minutes(text: str | None) -> float | None:
    """Read a number of quiet minutes as it is stored or typed.

    Args:
        text: The stored preference, or ``None`` when there is none.

    Returns:
        The minutes (0: never); ``None`` when the text is no such number.
    """
    try:
        minutes = float(text) if text is not None else -1.0
    except ValueError:
        return None
    return minutes if math.isfinite(minutes) and minutes >= 0 else None


def chosen_settings() -> ChosenSettings:
    """Return what a live transcript starts with unless it is told otherwise.

    What was chosen in the Live tab's Settings box on the page (kept in the
    history database) comes before what ``.env`` says, which comes before
    the app's own defaults. A stored value that is no longer valid is passed
    over.

    Returns:
        The languages, the model's delay, the labels for who spoke, the
        quiet minutes after which a session ends, the small window (whether
        it has Mark, whether it is left out of screen captures, its
        shortcut), the pause that ends a paragraph, and the names and terms
        (emptied in Settings: none, whatever ``.env`` names).
    """
    settings = get_settings()
    stored = db.get_preferences()
    languages = split_list(settings.live_languages)
    if PREFERENCE_LANGUAGES in stored:
        codes = split_list(stored[PREFERENCE_LANGUAGES])
        if all(code in LIVE_LANGUAGES for code in codes):
            languages = codes
    delay = stored.get(PREFERENCE_DELAY)
    if delay not in LIVE_DELAYS:
        delay = settings.live_delay
    who = {WHO_ON: True, WHO_OFF: False}.get(
        stored.get(PREFERENCE_WHO, ""), settings.live_who
    )
    quiet = quiet_minutes(stored.get(PREFERENCE_QUIET_STOP))
    window = {WINDOW_ON: True, WINDOW_OFF: False}.get(
        stored.get(PREFERENCE_WINDOW, ""), settings.live_window
    )
    pause = paragraph_pause(stored.get(PREFERENCE_PARAGRAPH_PAUSE))
    keywords = tuple(split_list(settings.live_keywords))
    if PREFERENCE_KEYWORDS in stored:
        keywords = typed_keywords(stored[PREFERENCE_KEYWORDS])
    # Stored empty: no shortcut. Stored as something that is no shortcut (or
    # not stored): the app's own.
    typed = stored.get(PREFERENCE_WINDOW_HOTKEY)
    shortcut = hotkey.parse(typed) or hotkey.parse(LIVE_WINDOW_HOTKEY)
    if typed is not None and not typed.strip():
        shortcut = None
    return ChosenSettings(
        languages=tuple(languages),
        delay=delay,
        who=who,
        quiet_stop_minutes=(
            settings.live_quiet_stop_minutes if quiet is None else quiet
        ),
        window=window,
        paragraph_pause=settings.live_paragraph_pause if pause is None else pause,
        keywords=keywords,
        window_mark=stored.get(PREFERENCE_WINDOW_MARK) == WINDOW_ON,
        window_private=stored.get(PREFERENCE_WINDOW_PRIVATE) != WINDOW_OFF,
        window_hotkey=shortcut.text if shortcut else "",
        window_stay=stored.get(PREFERENCE_WINDOW_STAY) != WINDOW_OFF,
    )


def default_transcript_path(started: datetime | None = None) -> Path:
    """Name a session's transcript file by the moment it starts.

    Args:
        started: That moment (default: now).

    Returns:
        ``data/live/live <date> <time>.txt``; the name sorts by time, like a
        recording's.
    """
    stamp = (started or datetime.now()).strftime(_TIME_FORMAT)
    return get_settings().live_dir / f"{LIVE_TRANSCRIPT_PREFIX}{stamp}.txt"


def cost_of(seconds_sent: float) -> float:
    """Return what that much sent sound costs, in USD."""
    return seconds_sent / 60 * LIVE_PRICE_PER_MINUTE


def save_to_history(result: LiveResult) -> int | None:
    """Keep a session's transcript in History, like a transcribed recording.

    The row is named after the transcript file and carries the session's
    length and its cost (an estimate: sent sound at the live model's price),
    in the shape a run's cost is saved in, so History shows and adds to it
    (a title asked for later) as for any other row.

    Args:
        result: How the session ended.

    Returns:
        The new row's id; ``None`` when nothing was said (no row is made).
    """
    text = read_text(result.transcript)
    if not text.strip():
        return None
    spent = {
        "requests": result.paragraphs,
        "seconds": result.seconds_sent,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": result.cost_usd,
        "estimated": True,
    }
    cost = {
        "provider": PROVIDER_OPENAI,
        "transcription": spent,
        "vision": None,
        "title": None,
        "cost_usd": result.cost_usd,
        "estimated": True,
    }
    db.init_db()
    return db.add_transcription(
        filename=Path(result.transcript).name,
        source_type="audio",
        model=LIVE_MODEL,
        provider=PROVIDER_OPENAI,
        with_timestamps=True,
        transcript=text,
        duration_minutes=round(result.seconds / 60, 2),
        elapsed_seconds=result.seconds,
        cost_usd=result.cost_usd,
        usage_json=json.dumps(cost),
    )


def _state_file(name: str) -> Path:
    """Return a file of the running session's state folder, creating the folder."""
    folder = get_settings().live_state_dir
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def is_running() -> bool:
    """Return True while a live session runs on this computer, in any process."""
    path = _state_file(LIVE_LOCK_FILENAME)
    try:
        handle = path.open("r+b")
    except OSError:
        return False
    with handle:
        return not try_lock(handle)


def request_stop() -> bool:
    """Ask the running session to finish.

    Returns:
        False when no session is running (nothing was asked).
    """
    if not is_running():
        return False
    _state_file(LIVE_STOP_FILENAME).write_text("stop", encoding="utf-8")
    return True


def request_pause() -> bool:
    """Ask the running session to stop listening until it is told to go on.

    It goes on running and keeping time; what is said meanwhile is neither
    heard nor sent, and the transcript says where the pause began and ended.
    The pause is quiet like any other: a session that would end by itself
    after so many quiet minutes still does.

    Returns:
        False when no session is running (nothing was asked).
    """
    if not is_running():
        return False
    _state_file(LIVE_PAUSE_FILENAME).write_text("pause", encoding="utf-8")
    return True


def request_resume() -> bool:
    """Ask the running session to listen again after a pause.

    Returns:
        False when no session is running (nothing was asked).
    """
    if not is_running():
        return False
    _remove(_state_file(LIVE_PAUSE_FILENAME))
    return True


def pause_asked() -> bool:
    """Return True while a pause is asked of the session (see :func:`request_pause`).

    What was asked, at once; the session's status says ``paused`` a moment
    later, once it has obeyed.
    """
    return _state_file(LIVE_PAUSE_FILENAME).exists()


def set_paused(paused: bool, wait: float = LIVE_PAUSE_WAIT_SECONDS) -> bool | None:
    """Pause the running session or let it go on, and wait until it says so.

    Args:
        paused: True to pause, False to resume.
        wait: Seconds to wait for the session's status to agree.

    Returns:
        ``None`` when no session is running; True once its status says what
        was asked; False when it had not said so in time (it still will).
    """
    if not (request_pause() if paused else request_resume()):
        return None
    deadline = time.monotonic() + wait
    while is_running():
        if bool((read_status() or {}).get("paused")) == paused:
            return True
        if time.monotonic() >= deadline:
            break
        time.sleep(LIVE_STATE_RETRY_SECONDS)
    return False


def request_mark(words: str = "") -> bool:
    """Mark this moment in the running session's transcript.

    The session writes a line of its own for it (``📌 (12:34) Marked.``), at
    its place among the paragraphs.

    Args:
        words: A few words to put beside the mark; may be empty.

    Returns:
        False when no session is running (nothing was marked).
    """
    if not is_running():
        return False
    line = " ".join(words.split())[:LIVE_MARK_MAX_CHARS]
    with _state_file(LIVE_MARK_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write(f"{line}\n")
    return True


def _window_file(pattern: str, session: int | None) -> Path:
    """Return a small window's file in the state folder.

    Args:
        pattern: :data:`config.LIVE_WINDOW_LOCK_FILENAME` or
            :data:`config.LIVE_WINDOW_SHOW_FILENAME`.
        session: The process id of the session the window is for; ``None``
            for the window that stands with the app.
    """
    whose = LIVE_WINDOW_STANDING if session is None else session
    return _state_file(pattern.format(whose))


def hold_window(session: int | None) -> IO[bytes] | None:
    """Say that a small window lives in this process.

    The window's process calls it and keeps what it gets for as long as it
    lives, shown or hidden: that is how another process knows whether there
    is a window to ask back (:func:`window_is_up`).

    Args:
        session: The session's process id; ``None`` for the window that
            stands with the app, whatever session runs.

    Returns:
        The locked file, open; ``None`` when another such window holds it
        already.
    """
    handle = _window_file(LIVE_WINDOW_LOCK_FILENAME, session).open("a+b")
    if try_lock(handle):
        return handle
    handle.close()
    return None


def window_is_up(session: int | None) -> bool:
    """Return True while such a small window lives, shown or hidden.

    Args:
        session: The session's process id; ``None`` for the window that
            stands with the app.
    """
    path = _window_file(LIVE_WINDOW_LOCK_FILENAME, session)
    try:
        handle = path.open("r+b")
    except OSError:
        return False
    with handle:
        return not try_lock(handle)


def request_window(session: int | None) -> None:
    """Ask a small window to come back on the screen.

    The window takes it at its next look (:func:`window_asked`), within about
    a second. Nothing takes it when no such window lives: see
    :func:`window_is_up`.

    Args:
        session: The session's process id; ``None`` for the window that
            stands with the app.
    """
    path = _window_file(LIVE_WINDOW_SHOW_FILENAME, session)
    path.write_text("show", encoding="utf-8")


def window_asked(session: int | None) -> bool:
    """Take a request to show a small window, if there is one.

    Args:
        session: The session's process id; ``None`` for the window that
            stands with the app.

    Returns:
        True once for every time it was asked since the last look.
    """
    path = _window_file(LIVE_WINDOW_SHOW_FILENAME, session)
    if not path.exists():
        return False
    _remove(path)
    return True


def past_sessions(count: int) -> list[dict[str, Any]]:
    """Return the last live sessions that History keeps, newest first.

    For the window that stands with the app: what its arrow lists while no
    session runs.

    Args:
        count: How many at most.

    Returns:
        For each its History row's ``id``, its ``title`` (empty when it has
        none), its file's name, when it was made (``created_at``, local
        time) and how many ``minutes`` it ran.
    """
    db.init_db()
    rows = [row for row in db.list_transcriptions() if row["model"] == LIVE_MODEL]
    return [
        {
            "id": row["id"],
            "title": row["title"] or "",
            "filename": row["filename"],
            "created_at": row["created_at"],
            "minutes": row["duration_minutes"] or 0.0,
        }
        for row in rows[:count]
    ]


def past_text(row_id: int) -> str:
    """Return the transcript of a live session that History keeps.

    Args:
        row_id: Its History row.

    Returns:
        The text; empty when the row is gone.
    """
    row = db.get_transcription(row_id)
    return str(row["transcript"]) if row else ""


def request_paragraph_pause(seconds: float) -> bool:
    """Ask the running session to end its paragraphs after another pause.

    The session takes it at its next look; from then on a paragraph ends
    after that much quiet, the one being spoken included.

    Args:
        seconds: The pause, as :func:`paragraph_pause` takes it.

    Returns:
        False when no session is running (nothing was asked).
    """
    if not is_running():
        return False
    path = _state_file(LIVE_PARAGRAPH_FILENAME)
    scratch = path.with_suffix(".tmp")
    # In one step, so the session never takes half a number; tried again
    # when the session is taking the one before this instant.
    for _ in range(LIVE_STATE_TRIES):
        try:
            scratch.write_text(f"{seconds:g}", encoding="utf-8")
            scratch.replace(path)
        except OSError:
            time.sleep(LIVE_STATE_RETRY_SECONDS)
            continue
        return True
    logger.warning("The new paragraph pause could not be handed to the session")
    return True


def set_paragraph_pause(
    seconds: float, wait: float = LIVE_PAUSE_WAIT_SECONDS
) -> bool | None:
    """Change the pause that ends a paragraph of the running session, and wait for it.

    Args:
        seconds: The pause, as :func:`paragraph_pause` takes it.
        wait: Seconds to wait for the session's status to say so.

    Returns:
        ``None`` when no session is running; True once its status names the
        new pause; False when it had not said so in time (it still will).
    """
    if not request_paragraph_pause(seconds):
        return None
    # As the session reads it back from the file.
    asked = float(f"{seconds:g}")
    deadline = time.monotonic() + wait
    while is_running():
        if (read_status() or {}).get("paragraph_pause") == asked:
            return True
        if time.monotonic() >= deadline:
            break
        time.sleep(LIVE_STATE_RETRY_SECONDS)
    return False


def transcript_moved(old_name: str, new_path: Path) -> bool:
    """Tell the latest session's status that its transcript has a new place.

    After the file was renamed or moved, so that the Live tab still finds the
    text of the session that ended last. Not while a session runs: that
    one's status is its own.

    Args:
        old_name: The transcript's file name as the status has it.
        new_path: Where the file is now.

    Returns:
        True when the status named that file and now names the new one.
    """
    if is_running():
        return False
    status = read_status()
    transcript = (status or {}).get("transcript") or ""
    if not status or Path(transcript).name != old_name:
        return False
    _write_status({**status, "transcript": str(new_path)}, sure=True)
    return True


def read_status() -> dict[str, Any] | None:
    """Return what the latest session last said about itself.

    Returns:
        Its status (see :func:`run`), still there after it has ended; ``None``
        when there has been no session. The file is replaced every second
        while a session runs, so a read that meets the writer is tried again
        rather than answered with "no session".
    """
    return _read_state(LIVE_STATUS_FILENAME)


def _read_state(name: str) -> dict[str, Any] | None:
    """Return what a file of the state folder says; ``None`` when there is none.

    Args:
        name: The file (the status, the sound check's).
    """
    path = _state_file(name)
    for _ in range(LIVE_STATE_TRIES):
        try:
            said = json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(LIVE_STATE_RETRY_SECONDS)
            continue
        return said if isinstance(said, dict) else None
    return None


def _write_status(status: dict[str, Any], sure: bool = False) -> None:
    """Replace the status file in one step, so a reader never sees half of it.

    Args:
        status: What to write.
        sure: Try again when a reader holds the file open this instant. The
            running session's writes need not (the next follows in a second);
            the first and the last one of a session have no next.
    """
    _write_state(LIVE_STATUS_FILENAME, status, sure)


def _write_state(name: str, said: dict[str, Any], sure: bool = False) -> None:
    """Replace a file of the state folder in one step.

    Args:
        name: The file (the status, the sound check's).
        said: What to write.
        sure: Try again when a reader holds the file open this instant.
    """
    path = _state_file(name)
    scratch = path.with_suffix(".tmp")
    for _ in range(LIVE_STATE_TRIES if sure else 1):
        try:
            scratch.write_text(json.dumps(said, ensure_ascii=False), encoding="utf-8")
            scratch.replace(path)
        except OSError:
            time.sleep(LIVE_STATE_RETRY_SECONDS if sure else 0)
            continue
        return
    if sure:
        logger.warning("%s could not be written", path.name)


def _taken(name: str, taken_name: str) -> str | None:
    """Take what was asked of the session through a file, and remove the file.

    Args:
        name: The file others write into (a mark, a new pause).
        taken_name: Its name while the session reads it.

    Returns:
        The file's text; ``None`` when nothing was asked.
    """
    taken = _state_file(taken_name)
    with suppress(OSError):
        # Taken away first, so that what is asked while this is read starts a
        # new file. Fails when there is none (nearly always), or while
        # somebody is writing into it: then at the next look.
        _state_file(name).replace(taken)
    try:
        text = taken.read_text(encoding="utf-8")
    except OSError:
        return None
    _remove(taken)
    return text


def _remove(path: Path) -> None:
    """Delete a file another process may be reading this instant; never raise."""
    for _ in range(LIVE_STATE_TRIES):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            time.sleep(LIVE_STATE_RETRY_SECONDS)
            continue
        return
    logger.warning("Could not delete %s", path)


def stop_and_wait() -> bool:
    """Ask the running session to finish, and wait until it has.

    Returns:
        True when no session runs any more; False when it was still finishing
        after :data:`config.LIVE_STOP_WAIT_SECONDS`.
    """
    request_stop()
    deadline = time.monotonic() + LIVE_STOP_WAIT_SECONDS
    while is_running():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


def read_text(path: str | Path | None) -> str:
    """Return a session's transcript as it stands, for whoever shows it.

    Args:
        path: The transcript file (a status's ``transcript``); may be empty.

    Returns:
        The text, or an empty string when there is no file (yet).
    """
    if not path:
        return ""
    try:
        # "replace": a read that meets the writer in the middle of a letter
        # shows one odd character for a second instead of failing.
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def start_process(
    api_key: str | None,
    languages: tuple[str, ...] = (),
    keywords: tuple[str, ...] = (),
    microphone: bool = True,
    delay: str = "",
    who: bool = True,
    quiet_stop_minutes: float | None = None,
    window: bool | None = None,
    paragraph_pause: float | None = None,
) -> str | None:
    """Start a live session with the page's choices, as a process of its own.

    What Start on the page does: the session must outlive the page's reruns
    and a closed browser tab, so it is the command line's ``live``, started
    apart (:func:`start_detached`), not a thread of the page.

    Args:
        api_key: The OpenAI key to use when the settings have none (the key
            typed into the page).
        languages: Language codes expected; empty means any language,
            whatever the settings say (the page shows the settings' choice
            in its field, so an emptied field is a choice too).
        keywords: Names and terms to recognise; empty means none.
        microphone: Also listen to the microphone.
        delay: One of :data:`config.LIVE_DELAYS`; empty leaves it to the
            settings.
        who: Mark each paragraph with who spoke.
        quiet_stop_minutes: End the session after this many minutes without
            speech (0: never); ``None`` leaves it to the settings.
        window: Show the small window with Stop; ``None`` leaves it to the
            settings.
        paragraph_pause: Seconds of quiet that end a paragraph; ``None``
            leaves it to the settings.

    Returns:
        ``None`` once the session is up; otherwise what stopped it from
        starting (see :func:`start_detached`).
    """
    # `--option=value`, so that a term starting with "-" is not read as an option.
    arguments = ["--quiet"]
    arguments += [f"--language={code}" for code in languages] or ["--any-language"]
    arguments += [f"--keyword={term}" for term in keywords] or ["--no-keywords"]
    if not microphone:
        arguments.append("--no-microphone")
    if delay:
        arguments.append(f"--delay={delay}")
    # Said either way: the page shows the choice, so the session must not
    # take another one from the settings.
    arguments.append("--who" if who else "--no-who")
    if quiet_stop_minutes is not None:
        arguments.append(f"--stop-after-quiet={quiet_stop_minutes:g}")
    if window is not None:
        arguments.append("--window" if window else "--no-window")
    if paragraph_pause is not None:
        arguments.append(f"--paragraph-pause={paragraph_pause:g}")
    return start_detached(arguments, api_key)


def start_detached(arguments: list[str], api_key: str | None = None) -> str | None:
    """Start ``cli.py live`` as a process of its own, and wait until it is up.

    For a session that must outlive whoever started it: the page (a rerun, a
    closed tab), or a command whose terminal or agent goes away (``live
    --detach``). Its answer (one JSON object) goes to a file in the state
    folder (:func:`read_answer`), its messages to another.

    Args:
        arguments: The ``live`` command's options, one item each
            (``--option=value``).
        api_key: The OpenAI key to use when the settings have none; handed
            over in the environment, never on the command line.

    Returns:
        ``None`` once the session is up (running, or still connecting after
        :data:`config.LIVE_START_WAIT_SECONDS`: its status then says how that
        ends); otherwise what stopped it from starting, in the command's own
        words where it gave any.
    """
    command = [sys.executable, str(BASE_DIR / "cli.py"), "live", *arguments]
    environment = dict(os.environ)
    if api_key and not get_settings().openai_api_key:
        # Not as OPENAI_API_KEY: the session's own load_dotenv(override=True)
        # would replace it with what .env says, an empty line included.
        environment["LIVE_API_KEY"] = api_key
    before = read_status()
    answer = _state_file(LIVE_PROCESS_OUT_FILENAME)
    messages = _state_file(LIVE_PROCESS_LOG_FILENAME)
    # No console window, and a process group of its own, so that Ctrl+C in the
    # terminal the page runs in does not end the meeting's transcript too.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    try:
        with answer.open("wb") as out, messages.open("wb") as log:
            process = subprocess.Popen(
                command,
                cwd=BASE_DIR,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=log,
                creationflags=flags,
            )
    except OSError as exc:
        return f"The live transcript could not be started: {exc}"
    deadline = time.monotonic() + LIVE_START_WAIT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        status = read_status()
        # `before`: the status of an earlier session that never said how it
        # ended still reads "running", and must not be taken for this one's.
        if (
            status != before
            and (status or {}).get("state") == STATE_RUNNING
            and is_running()
        ):
            return None
        time.sleep(0.2)
    if process.poll() is None:
        if is_running():
            # It holds the lock and is still connecting; its status will say.
            return None
        # Not even the lock after all this time: do not leave behind a process
        # that might start listening later, after the page said it had not.
        process.kill()
        return "The live transcript did not start in time."
    try:
        said = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        said = {}
    return said.get("message") or "The live transcript stopped as soon as it started."


def read_answer(wait: float = 0.0) -> dict[str, Any] | None:
    """Return what the latest session answered at its end, if it was started apart.

    A session started as a process of its own writes its one answer (what
    ``cli.py live`` prints: the result, the History row) to a file in the
    state folder. That file is emptied at each such start and left alone by
    a session run in a terminal, so an answer that is not the latest
    session's (another ``started_at`` than the status has) is not returned.

    Args:
        wait: Seconds to wait for an answer that is still being written: a
            session frees its lock before it has made its History row and
            asked for its title. The waiting ends sooner once the session's
            process is gone, because no answer can come then.

    Returns:
        The answer; ``None`` when the latest session left none (it runs in a
        terminal of its own, it was ended from outside, or it is still
        running).
    """
    path = _state_file(LIVE_PROCESS_OUT_FILENAME)
    deadline = time.monotonic() + wait
    while True:
        # Looked at before the file is read: whatever a process wrote is all
        # there once it is gone, so a file still empty then stays empty.
        writer = (read_status() or {}).get("pid")
        gone = isinstance(writer, int) and not process_alive(writer)
        try:
            answer = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            # Empty, half written, or held by its writer this instant.
            answer = None
        if isinstance(answer, dict):
            latest = (read_status() or {}).get("started_at")
            return answer if answer.get("started_at") == latest else None
        if gone or time.monotonic() >= deadline:
            return None
        time.sleep(LIVE_WAIT_POLL_SECONDS)


def process_alive(pid: int) -> bool:
    """Say whether a process with that id is running on this computer.

    Args:
        pid: A process id, as a session's status carries its own.

    Returns:
        False once that process has ended. True also for a process that may
        not be looked at, or when the id has been given to another one since.
    """
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    synchronize, access_denied, still_running = 0x00100000, 5, 0x102
    handle = kernel.OpenProcess(synchronize, False, pid)
    if not handle:
        return ctypes.get_last_error() == access_denied
    try:
        return kernel.WaitForSingleObject(handle, 0) == still_running
    finally:
        kernel.CloseHandle(handle)


def wait_until_over() -> None:
    """Return once no live session runs on this computer (at once, if none does)."""
    while is_running():
        time.sleep(LIVE_WAIT_POLL_SECONDS)


@contextmanager
def _only_session() -> Iterator[None]:
    """Hold the lock that says a live session is running here.

    Raises:
        LiveError: If another session holds it.
    """
    handle = _state_file(LIVE_LOCK_FILENAME).open("a+b")
    # A look at the lock (`is_running`, from the page that is starting this
    # very session) holds it for an instant: try for a moment before
    # concluding that another session runs.
    deadline = time.monotonic() + LIVE_LOCK_RETRY_SECONDS
    while not (locked := try_lock(handle)) and time.monotonic() < deadline:
        time.sleep(0.05)
    if not locked:
        handle.close()
        raise LiveError(
            "A live transcript is already running on this computer. Stop it "
            "first (`cli.py live --stop`, or Stop on the page)."
        )
    try:
        yield
    finally:
        handle.close()


class _Runner:
    """One session from the first sound to the last paragraph."""

    def __init__(
        self,
        request: LiveRequest,
        stop: threading.Event,
        connect: Connect,
        on_paragraph: Callable[[str], None] | None,
    ) -> None:
        self.request = request
        self.stop = stop
        self.connect = connect
        self.started = datetime.now()
        self.began = time.monotonic()
        self.detector = PauseDetector(
            who=request.who, pause_ms=round(request.paragraph_pause * 1000)
        )
        self.transcript = LiveTranscript(
            request.transcript, on_paragraph, pause=request.paragraph_pause
        )
        self.session: _Session | None = None
        self.failure: AppError | None = None
        # True while the session was asked to hear nothing (`request_pause`).
        self.paused = False
        # Each device's loudest moment since the status was last written.
        self._loud: list[int] = []
        self._update = session_update(
            request.languages, request.keywords, request.prompt, request.delay
        )
        self._status_due = 0.0
        # While the connection is away: since when (None: it holds), when the
        # next try is due, how long the wait after it, and what the last said.
        self._outage_since: float | None = None
        self._retry_at = 0.0
        self._retry_wait = LIVE_RECONNECT_WAIT_SECONDS
        self._problem: AppError | None = None
        self._renew_at = 0.0
        # After how many minutes without speech the session ends by itself
        # (0: never; a recording ends by itself anyway), and from which
        # moment of the session quiet is counted at the earliest.
        self._quiet_stop = (
            request.quiet_stop_minutes if request.source == LIVE_SOURCE_CAPTURE else 0.0
        )
        self._quiet_from = 0.0

    def quiet_seconds(self) -> float:
        """Return how long nothing has been said, by the session's own clock.

        Zero while that cannot be told: a turn is open or waits for its
        text, or the connection is away. The time it was away is not counted
        afterwards either: nobody was listening. A pause is counted: it is
        quiet somebody asked for, and a session forgotten while paused must
        end by itself like any other.
        """
        if not self.session or self.transcript.unsettled:
            return 0.0
        since = max(self.transcript.spoke_until, self._quiet_from)
        return max(0.0, self.detector.heard_ms / 1000 - since)

    def quiet_too_long(self) -> str:
        """Return why the session ends now for lack of speech; empty when it goes on."""
        minutes = self._quiet_stop
        if not minutes or self.quiet_seconds() < minutes * 60:
            return ""
        if self.paused:
            return (
                f"Stopped by itself: it was paused, and nothing had been said "
                f"for {minutes:g} minutes."
            )
        if self.transcript.spoke_until:
            return f"Stopped by itself: nothing was said for {minutes:g} minutes."
        # Not one word in all that time is rarely a silent meeting.
        return (
            f"Stopped by itself: nothing was heard in {minutes:g} minutes. If "
            "people were speaking, it listened to the wrong device: `live "
            "--check` (Test the sound on the page) says what arrives."
        )

    def on_event(self, event: dict[str, Any]) -> None:
        """Take an event from the reader thread."""
        if event.get("type") != "error":
            self.transcript.handle(event)
            return
        code = (event.get("error") or {}).get("code")
        if code == _EMPTY_COMMIT_CODE:
            self.transcript.commit_refused()
            return
        error = _event_error(event)
        logger.warning("Live session error: %s", error)
        if isinstance(error, OpenAIAccountError):
            self.failure = error

    def open(self) -> None:
        """Open a session with OpenAI."""
        self.session = _open_session(
            self.request.api_key, self._update, self.on_event, self.connect
        )

    def close(self) -> None:
        """Close the open session, if any."""
        if self.session:
            self.session.close()
            self.session = None

    def take(self, chunk: bytes) -> None:
        """Pass one piece of sound through the pause detector to the session.

        While the connection is away the sound only moves the clock: there is
        nowhere to send it, and it must not be counted as sent. The same
        while the session is paused: it was asked not to hear it.
        """
        asked = pause_asked()
        if asked != self.paused:
            self._pause(asked)
        for index, level in enumerate(_loudest(chunk)):
            if index == len(self._loud):
                self._loud.append(0)
            self._loud[index] = max(self._loud[index], level)
        if not self.session:
            self.detector.skip(chunk)
            self._quiet_from = self.detector.heard_ms / 1000
            return
        if self.paused:
            self.detector.skip(chunk)
            return
        for step in self.detector.feed(chunk):
            self.apply(step)

    def _pause(self, paused: bool) -> None:
        """Stop listening, or listen again, and say so in the transcript.

        What was being said when the pause came still gets its text: the
        open turn ends there.
        """
        at = self.detector.heard_ms / 1000
        if paused:
            for step in self.detector.flush():
                self.apply(step)
            self.transcript.paused(at)
        else:
            self.transcript.resumed(at)
        self.paused = paused
        logger.info("Live session %s", "paused" if paused else "listening again")

    def take_marks(self) -> None:
        """Write the moments marked since the last look into the transcript."""
        marks = _taken(LIVE_MARK_FILENAME, LIVE_MARK_TAKEN_FILENAME)
        if marks is None:
            return
        at = self.detector.heard_ms / 1000
        for words in marks.splitlines():
            self.transcript.mark(at, words)

    def take_changes(self) -> None:
        """Take the pause that ends a paragraph, when another one was asked for."""
        asked = _taken(LIVE_PARAGRAPH_FILENAME, LIVE_PARAGRAPH_TAKEN_FILENAME)
        seconds = paragraph_pause(asked.strip()) if asked else None
        if seconds is None or seconds == self.request.paragraph_pause:
            return
        self.request = replace(self.request, paragraph_pause=seconds)
        self.detector.set_pause(round(seconds * 1000))
        self.transcript.pause = seconds
        # Said at once: whoever asked is waiting for the status to say so.
        self._status_due = 0.0
        logger.info("Live session: a paragraph now ends after %g s of quiet", seconds)

    def apply(self, step: Step) -> None:
        """Do what one step of the pause detector says."""
        if not self.session:
            return
        if step.kind == "start":
            self.transcript.turn_started(step.at)
        elif step.kind == "audio":
            for offset in range(0, len(step.audio), _CHUNK_BYTES):
                piece = step.audio[offset : offset + _CHUNK_BYTES]
                self.session.send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(piece).decode("ascii"),
                    }
                )
        elif step.kind == "commit":
            self.transcript.turn_ended(step.at, step.who, step.cut)
            self.session.send({"type": "input_audio_buffer.commit"})
        else:
            self.session.send({"type": "input_audio_buffer.clear"})
            self.transcript.turn_dropped()

    def look_after(self) -> None:
        """Between two pieces of sound: errors, a lost or an old session, the status."""
        if self.failure:
            raise self.failure
        now = time.monotonic()
        if self.session and self.session.lost.is_set():
            self._connection_lost(now)
        if not self.session:
            self._connect_again(now)
        elif self._outage_since is not None:
            if now - self.session.opened >= LIVE_RECONNECT_STABLE_SECONDS:
                # The new session held: the outage is over.
                self._outage_since = None
                self._retry_wait = LIVE_RECONNECT_WAIT_SECONDS
        else:
            self._renew_if_old(now)
        self.take_marks()
        self.take_changes()
        self.transcript.tick()
        if time.monotonic() >= self._status_due:
            self._status_due = time.monotonic() + LIVE_STATUS_INTERVAL_SECONDS
            _write_status(self.status(STATE_RUNNING))
            self._loud = []

    def _connection_lost(self, now: float) -> None:
        """Take note that the connection is gone; the next tries follow by themselves.

        The session's loop goes on meanwhile, so time passes for the
        paragraphs to come and Stop is obeyed. The place is marked in the
        transcript once per outage: a session that opens and dies again
        within seconds is the same outage, and waits longer each time.
        """
        logger.warning("Live session: the connection was lost; opening it again")
        self.close()
        self.detector.abandon()
        first = self._outage_since is None
        if first:
            self._outage_since = now
            self._retry_wait = LIVE_RECONNECT_WAIT_SECONDS
        else:
            self._retry_wait = min(
                self._retry_wait * 2, LIVE_RECONNECT_MAX_WAIT_SECONDS
            )
        self.transcript.connection_lost(self.detector.heard_ms / 1000, mark=first)
        self._retry_at = now + self._retry_wait

    def _connect_again(self, now: float) -> None:
        """Try to open a session when the next try is due.

        Raises:
            OpenAIAccountError: If OpenAI now refuses the key or the account.
            LiveError: If no session held for the time allowed.
        """
        if now < self._retry_at:
            return
        since = self._outage_since if self._outage_since is not None else now
        if now - since >= LIVE_RECONNECT_GIVE_UP_MINUTES * 60:
            raise LiveError(
                "The connection to OpenAI was lost and could not be opened again "
                f"in {LIVE_RECONNECT_GIVE_UP_MINUTES:g} minutes: {self._problem}"
            )
        try:
            self.open()
        except OpenAIAccountError:
            raise
        except LiveError as exc:
            self._problem = exc
            self._retry_wait = min(
                self._retry_wait * 2, LIVE_RECONNECT_MAX_WAIT_SECONDS
            )
            self._retry_at = time.monotonic() + self._retry_wait
            logger.warning(
                "Live session: still no connection (%s); next try in %.0f s",
                exc,
                self._retry_wait,
            )
        else:
            logger.info("Live session: connected again after %.0f s", now - since)

    def _renew_if_old(self, now: float) -> None:
        """Open a fresh session before OpenAI's cap closes this one, between two turns.

        The new one is opened first and the old one closed after: if the new
        one cannot be opened, the old one is still there and the renewal is
        tried again later, instead of the meeting's transcript ending on one
        failed connection.
        """
        old = self.session
        if old is None or now < self._renew_at:
            return
        if now - old.opened < LIVE_SESSION_MINUTES * 60:
            return
        if self.detector.in_turn or self.transcript.unsettled:
            return
        try:
            self.open()
        except AppError as exc:
            self._renew_at = time.monotonic() + LIVE_RENEW_RETRY_SECONDS
            logger.warning(
                "The live session could not be renewed (%s); the old one is kept",
                exc,
            )
            return
        logger.info("Live session renewed after %.0f minutes", (now - old.opened) / 60)
        old.close()

    def finish(self) -> None:
        """Close the last turn, wait for the texts on their way, write what there is."""
        self.take_marks()
        for step in self.detector.flush():
            self.apply(step)
        deadline = time.monotonic() + LIVE_FINISH_WAIT_SECONDS
        while self.session and self.transcript.unsettled:
            if time.monotonic() >= deadline or self.failure:
                break
            if self.session.lost.is_set():
                break
            self.transcript.tick()
            time.sleep(0.05)
        self.transcript.settle()

    def status(self, state: str, message: str = "") -> dict[str, Any]:
        """Describe the session as it stands, for the status file and the result."""
        sent = self.detector.sent_ms / 1000
        return {
            "state": state,
            # The session's process: its small window knows its session by it.
            "pid": os.getpid(),
            # False while the connection to OpenAI is away and being opened again.
            "connected": self.session is not None,
            # True while it was asked to hear nothing (Pause).
            "paused": self.paused,
            "transcript": str(self.request.transcript),
            "source": self.request.source,
            "model": LIVE_MODEL,
            "languages": list(self.request.languages),
            "delay": self.request.delay,
            "who": self.request.who,
            "paragraph_pause": self.request.paragraph_pause,
            "started_at": self.started.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.monotonic() - self.began, 1),
            "seconds_sent": round(sent, 1),
            "paragraphs": self.transcript.paragraphs,
            "cost_usd": round(cost_of(sent), 4),
            "last": self.transcript.last,
            "tail": self.transcript.tail,
            # How long nothing has been said, and after how many such minutes
            # the session ends by itself (0: never).
            "quiet_seconds": round(self.quiet_seconds()),
            "quiet_stop_minutes": self._quiet_stop,
            # How loud each device was at its loudest since the last status
            # (see `_levels`); None while it does not listen: before it is
            # up, while it is paused, once it is over.
            "levels": (
                _levels(self._loud, self.request.source == LIVE_SOURCE_FILE)
                if state == STATE_RUNNING and not self.paused
                else None
            ),
            "message": message,
        }


def run(
    request: LiveRequest,
    *,
    stop: threading.Event | None = None,
    on_paragraph: Callable[[str], None] | None = None,
    chunks: Iterator[bytes] | None = None,
    connect: Connect | None = None,
) -> LiveResult:
    """Run one live session until its source ends or it is told to stop.

    The session ends when ``stop`` is set, when another process asks through
    :func:`request_stop`, when the source ends (a file), after the request's
    longest time, or once nothing has been said for the request's quiet
    minutes. Its text is in the request's transcript file from the first
    paragraph on, and :func:`read_status` shows how it stands, once a second.
    While it runs it can be paused (:func:`request_pause`), a moment of it
    marked (:func:`request_mark`), and the pause that ends its paragraphs
    changed (:func:`request_paragraph_pause`).

    Args:
        request: What to listen to and how.
        stop: Set it to end the session (default: only the other ways).
        on_paragraph: Called with each paragraph as it is written.
        chunks: The sound, instead of the request's source (for tests).
        connect: Opens the socket, instead of the real one (for tests).

    Returns:
        How it ended. A failure after the start is returned, not raised: the
        text so far is in the file, and ``message`` says what went wrong.

    Raises:
        LiveError: If another session is running, or this one cannot start.
        OpenAIAccountError: If OpenAI refuses the key or the account at the start.
        FfmpegMissingError: If the file source has no ffmpeg.
    """
    stop = stop or threading.Event()
    with _only_session():
        stop_file = _state_file(LIVE_STOP_FILENAME)
        # What was asked of the session before this one is not asked of it.
        asked = [
            stop_file,
            _state_file(LIVE_PAUSE_FILENAME),
            _state_file(LIVE_MARK_FILENAME),
            _state_file(LIVE_MARK_TAKEN_FILENAME),
            _state_file(LIVE_PARAGRAPH_FILENAME),
            _state_file(LIVE_PARAGRAPH_TAKEN_FILENAME),
        ]
        for leftover in asked:
            _remove(leftover)
        # Nor what earlier sessions' windows left behind. This session's own
        # window may be up already and is left alone; one that still stands
        # over an earlier session's end holds its file, which then stays.
        patterns = (LIVE_WINDOW_LOCK_FILENAME, LIVE_WINDOW_SHOW_FILENAME)
        # Nor is the window that stands with the app an earlier session's.
        keep = (os.getpid(), LIVE_WINDOW_STANDING)
        own = {pattern.format(whose) for pattern in patterns for whose in keep}
        for pattern in patterns:
            for leftover in stop_file.parent.glob(pattern.format("*")):
                if leftover.name not in own:
                    with suppress(OSError):
                        leftover.unlink()
        runner = _Runner(request, stop, connect or _connect, on_paragraph)
        # From the first instant the status is this session's own: whoever
        # looks (the page that started it, `live --status`) must not read the
        # session before it, and a start that fails must say why.
        _write_status(runner.status(STATE_STARTING), sure=True)
        try:
            runner.open()
        except AppError as exc:
            # Nothing was heard: leave no empty transcript behind.
            _remove(request.transcript)
            failed = runner.status(STATE_FAILED, str(exc))
            _write_status({**failed, "transcript": ""}, sure=True)
            raise
        _write_status(runner.status(STATE_RUNNING), sure=True)
        logger.info(
            "Live transcript started: source=%s languages=%s -> %s",
            request.source,
            ",".join(request.languages) or "any",
            request.transcript.name,
        )
        if chunks is None:
            chunks = (
                play_file(request.recording, stop)
                if request.source == LIVE_SOURCE_FILE and request.recording
                else capture(stop, request.microphone)
            )
        state, message = STATE_DONE, ""
        try:
            for chunk in chunks:
                if stop.is_set() or stop_file.exists():
                    state = STATE_STOPPED
                    break
                minutes = (time.monotonic() - runner.began) / 60
                if request.max_minutes and minutes >= request.max_minutes:
                    state = STATE_STOPPED
                    message = f"Stopped after {request.max_minutes:g} minutes."
                    break
                message = runner.quiet_too_long()
                if message:
                    state = STATE_STOPPED
                    break
                runner.take(chunk)
                runner.look_after()
            runner.finish()
            if runner.failure:
                raise runner.failure
        except AppError as exc:
            state, message = STATE_FAILED, str(exc)
            logger.error("Live transcript failed: %s", exc)
        except Exception as exc:
            # Not a refusal but a fault (of this code, or of the system under
            # it). The session still ends the way every other does: with the
            # text so far in its file and a status that says what happened,
            # not with "running" left behind for ever.
            state = STATE_FAILED
            message = (
                "The live transcript stopped on an unexpected error "
                f"({type(exc).__name__}: {exc}); the text up to there is kept."
            )
            logger.exception("Live transcript failed unexpectedly")
        finally:
            stop.set()
            if state == STATE_FAILED:
                # What was said up to the failure still gets its text, where
                # the session can still give it, and is written.
                try:
                    runner.finish()
                except Exception:
                    logger.exception("The last texts of the live session were lost")
                    runner.transcript.settle()
            close = getattr(chunks, "close", None)
            if close:
                with suppress(RuntimeError, ValueError, OSError):
                    close()
            runner.close()
            for leftover in asked:
                _remove(leftover)
        # A session that is over is not paused, whatever it was when it ended.
        runner.paused = False
        final = runner.status(state, message)
        if not runner.transcript.paragraphs:
            # Nothing was said: no empty file is left to be mistaken for a transcript.
            _remove(request.transcript)
            final["transcript"] = ""
        _write_status(final, sure=True)
        logger.info(
            "Live transcript %s: %.0f s, %.0f s sent, %d paragraphs",
            state,
            final["seconds"],
            final["seconds_sent"],
            final["paragraphs"],
        )
        fields = {key: final[key] for key in asdict(LiveResult("", "", "", ""))}
        return LiveResult(**fields)
