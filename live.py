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
on a computer, as its own process; other processes (the page, a second
command) see it through a locked file, read its status file and stop it with
a stop file.

This module is UI-agnostic — it never imports Streamlit. What the API takes
and answers is written down in ``docs/live-mode-spec.md``.
"""

import audioop
import base64
import json
import os
import subprocess
import sys
import threading
import time
from array import array
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus
from websockets.sync.client import connect as _websocket_connect

import audio
import db
import serbian
from checkpoints import try_lock
from config import (
    BASE_DIR,
    LIVE_CAPTURE_BACKLOG_SECONDS,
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
    LIVE_LOCK_FILENAME,
    LIVE_LOCK_RETRY_SECONDS,
    LIVE_MAX_TURN_SECONDS,
    LIVE_MIN_SPEECH_MS,
    LIVE_MODEL,
    LIVE_NOISE_FACTOR,
    LIVE_NOISE_WARMUP_MS,
    LIVE_NOISE_WINDOW_MS,
    LIVE_ORDER_WAIT_SECONDS,
    LIVE_PAUSE_MS,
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
    LIVE_SESSION_MINUTES,
    LIVE_SHORT_PAUSE_MS,
    LIVE_SILENCE_RMS,
    LIVE_SOFT_TURN_SECONDS,
    LIVE_SOURCE_FILE,
    LIVE_START_WAIT_SECONDS,
    LIVE_STATE_RETRY_SECONDS,
    LIVE_STATE_TRIES,
    LIVE_STATUS_FILENAME,
    LIVE_STATUS_INTERVAL_SECONDS,
    LIVE_STOP_FILENAME,
    LIVE_STOP_WAIT_SECONDS,
    LIVE_TRANSCRIPT_PREFIX,
    LIVE_WHO_BOTH,
    LIVE_WHO_LABELS,
    LIVE_WHO_ME,
    LIVE_WHO_SHARE,
    LIVE_WHO_SWITCH_MS,
    LIVE_WHO_THEM,
    LIVE_WS_URL,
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
    """

    kind: str
    audio: bytes = b""
    at: float = 0.0
    who: str = ""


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

    Attributes:
        in_turn: True while a turn is open (speech has started and has not
            been committed or dropped).
        heard_ms: Milliseconds of sound fed in so far, silence included.
        sent_ms: Milliseconds of sound passed on for sending.
    """

    def __init__(self, who: bool = True) -> None:
        """Start idle, with nothing heard.

        Args:
            who: Tell the two sides apart when the sound says what each
                device gave; off, every turn is of nobody known and ends
                only at a pause.
        """
        self.in_turn = False
        self.heard_ms = 0
        self.sent_ms = 0
        self._who = who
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
        pause = LIVE_SHORT_PAUSE_MS if long_turn else LIVE_PAUSE_MS
        if self._quiet_ms >= pause or self._turn_ms >= LIVE_MAX_TURN_SECONDS * 1000:
            steps.append(self._close())
        return steps

    def _close(self) -> Step:
        """Leave the open turn: commit it, or drop it when it held no speech."""
        self.in_turn = False
        if self._speech_ms < LIVE_MIN_SPEECH_MS:
            return Step("drop")
        return Step("commit", at=self._spoke_ms / 1000, who=self._spoke())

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


def capture(stop: threading.Event, microphone: bool = True) -> Iterator[bytes]:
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
        if microphone:
            try:
                device = manager.get_default_wasapi_device(d_in=True)
                inputs.append(listen(manager, device))
                logger.info("Live capture: and to %s", device["name"])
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
            "key in the sidebar."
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
    empty when that is not known).
    """

    at: float
    ended: float
    committed: float
    text: str | None = None
    lost: bool = False
    failed: bool = False
    who: str = ""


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

    A turn whose speaker is known begins with that side's label after its
    time (``(0:12) Me: …``, :data:`config.LIVE_WHO_LABELS`), and continues
    only a paragraph of the same side: a "Yes." is not put into the mouth of
    whoever asked.

    Attributes:
        path: The file the paragraphs are appended to.
        paragraphs: How many paragraphs of speech have been written (the
            ``⚠️`` lines are not counted, nor is a turn that continued a
            paragraph).
        last: The paragraph or line written last, as it stands (empty before
            the first).
    """

    def __init__(
        self,
        path: Path,
        on_paragraph: Callable[[str], None] | None = None,
    ) -> None:
        """Create the file, empty.

        Args:
            path: Where the transcript goes; its folder is created.
            on_paragraph: Called with each turn's text as it is written,
                with the moment it was said (also when the file continues
                the paragraph before it instead of starting one).
        """
        self.path = path
        self.paragraphs = 0
        self.last = ""
        self._on_paragraph = on_paragraph
        self._lock = threading.RLock()
        # Turns begun and not yet answered with "committed": when the speech
        # of each began and, once the turn is closed, ended, and who spoke.
        self._starts: deque[tuple[float, float, str]] = deque()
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
        self._to_latin = get_settings().serbian_latin
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    def turn_started(self, at: float) -> None:
        """Note that a turn began ``at`` seconds into the session."""
        with self._lock:
            self._starts.append((at, at, ""))

    def turn_ended(self, at: float, who: str = "") -> None:
        """Note when the speech of the turn begun last ended, and who spoke.

        Args:
            at: Seconds from the session's start.
            who: A key of :data:`config.LIVE_WHO_LABELS`, or empty when the
                speaker is not known.
        """
        with self._lock:
            if self._starts:
                self._starts[-1] = (self._starts[-1][0], at, who)

    def turn_dropped(self) -> None:
        """Forget the turn that was started last and will not be committed."""
        with self._lock:
            if self._starts:
                self._starts.pop()
            for item_id in [i for i in self._partial if i not in self._turns]:
                del self._partial[item_id]

    def commit_refused(self) -> None:
        """Forget the oldest turn whose commit OpenAI refused as empty.

        No ``committed`` event follows such a commit, so its start would stay
        at the head of the queue and give its time to the next turn.
        """
        with self._lock:
            if self._starts:
                self._starts.popleft()

    def handle(self, event: dict[str, Any]) -> None:
        """Take one event of the session.

        Args:
            event: A server event; kinds this class does not know are ignored.
        """
        kind = event.get("type")
        item_id = event.get("item_id") or ""
        with self._lock:
            if kind == "input_audio_buffer.committed":
                at, ended, who = (
                    self._starts.popleft() if self._starts else (0.0, 0.0, "")
                )
                self._turns[item_id] = _Turn(
                    at=at, ended=ended, committed=time.monotonic(), who=who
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
                text = (turn.text or "").strip()
                if text:
                    self._say(turn, text)
                elif turn.failed or not turn.lost:
                    self._append(self._missing(turn.at, turn.failed), note=True)
            self._turns.clear()
            for at, *_ in self._starts:
                self._append(self._missing(at), note=True)
            self._starts.clear()
            self._partial.clear()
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
        """Write the turns at the head of the queue that have their text."""
        now = time.monotonic()
        for item_id in list(self._turns):
            turn = self._turns[item_id]
            waited = now - turn.committed
            if turn.text is None and not turn.lost and waited < LIVE_ORDER_WAIT_SECONDS:
                return
            del self._turns[item_id]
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
        so far (an "Okay," before what somebody goes on to say). Two turns of
        more words each are never joined, nor are turns of different sides.
        """
        short = len(text.split()) <= LIVE_JOIN_WORDS
        near = (
            self._open_end is not None
            and turn.at - self._open_end <= LIVE_JOIN_GAP_SECONDS
            and turn.who == self._open_who
        )
        moment = self._moment(turn.at, turn.who)
        if near and (short or self._open_short):
            self._append(text, joined=moment)
            self._open_short = self._open_short and short
        else:
            self._append(f"{moment}{text}")
            self._open_short = short
        self._open_end = turn.ended
        self._open_who = turn.who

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


@dataclass
class LiveResult:
    """How a live session ended.

    Attributes:
        state: :data:`STATE_DONE` (its source ended), :data:`STATE_STOPPED`
            (it was told to stop, or reached its longest time) or
            :data:`STATE_FAILED`.
        transcript: The file with the text; empty when nothing was said (no
            file is left then).
        source: Where the sound came from.
        started_at: Local time the session began, ``YYYY-MM-DD HH:MM:SS``.
        seconds: How long the session ran.
        seconds_sent: Sound sent to OpenAI (what is paid for).
        paragraphs: Paragraphs written.
        cost_usd: The sent sound at the model's price; an estimate.
        message: Why it stopped or failed, when there is something to say.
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


def chosen_settings() -> tuple[tuple[str, ...], str, bool]:
    """Return what a live transcript starts with unless it is told otherwise.

    What was chosen in Settings on the page (kept in the history database)
    comes before what ``.env`` says, which comes before the app's own
    defaults. A stored value that is no longer valid is passed over.

    Returns:
        The language codes expected (empty: any language), the model's
        delay, and whether each paragraph is marked with who spoke.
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
    return tuple(languages), delay, who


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


def read_status() -> dict[str, Any] | None:
    """Return what the latest session last said about itself.

    Returns:
        Its status (see :func:`run`), still there after it has ended; ``None``
        when there has been no session. The file is replaced every second
        while a session runs, so a read that meets the writer is tried again
        rather than answered with "no session".
    """
    path = _state_file(LIVE_STATUS_FILENAME)
    for _ in range(LIVE_STATE_TRIES):
        try:
            status = json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(LIVE_STATE_RETRY_SECONDS)
            continue
        return status if isinstance(status, dict) else None
    return None


def _write_status(status: dict[str, Any], sure: bool = False) -> None:
    """Replace the status file in one step, so a reader never sees half of it.

    Args:
        status: What to write.
        sure: Try again when a reader holds the file open this instant. The
            running session's writes need not (the next follows in a second);
            the first and the last one of a session have no next.
    """
    path = _state_file(LIVE_STATUS_FILENAME)
    scratch = path.with_suffix(".tmp")
    for _ in range(LIVE_STATE_TRIES if sure else 1):
        try:
            scratch.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
            scratch.replace(path)
        except OSError:
            time.sleep(LIVE_STATE_RETRY_SECONDS if sure else 0)
            continue
        return
    if sure:
        logger.warning("The live session's status could not be written")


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
) -> str | None:
    """Start a live session as a process of its own, and wait until it is up.

    What Start on the page does: the session must outlive the page's reruns
    and a closed browser tab, so it is the command line's ``live``, started
    apart, not a thread of the page. Its answer (one JSON object) goes to a
    file in the state folder, its messages to another.

    Args:
        api_key: The OpenAI key to use when the settings have none (the key
            typed into the page); handed over in the environment, never on
            the command line.
        languages: Language codes expected; empty means any language,
            whatever the settings say (the page shows the settings' choice
            in its field, so an emptied field is a choice too).
        keywords: Names and terms to recognise; empty means none.
        microphone: Also listen to the microphone.
        delay: One of :data:`config.LIVE_DELAYS`; empty leaves it to the
            settings.
        who: Mark each paragraph with who spoke.

    Returns:
        ``None`` once the session is up (running, or still connecting after
        :data:`config.LIVE_START_WAIT_SECONDS`: its status then says how that
        ends); otherwise what stopped it from starting, in the command's own
        words where it gave any.
    """
    # `--option=value`, so that a term starting with "-" is not read as an option.
    command = [sys.executable, str(BASE_DIR / "cli.py"), "live", "--quiet"]
    command += [f"--language={code}" for code in languages] or ["--any-language"]
    command += [f"--keyword={term}" for term in keywords] or ["--no-keywords"]
    if not microphone:
        command.append("--no-microphone")
    if delay:
        command.append(f"--delay={delay}")
    # Said either way: the page shows the choice, so the session must not
    # take another one from the settings.
    command.append("--who" if who else "--no-who")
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
        self.detector = PauseDetector(who=request.who)
        self.transcript = LiveTranscript(request.transcript, on_paragraph)
        self.session: _Session | None = None
        self.failure: AppError | None = None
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
        nowhere to send it, and it must not be counted as sent.
        """
        if not self.session:
            self.detector.skip(chunk)
            return
        for step in self.detector.feed(chunk):
            self.apply(step)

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
            self.transcript.turn_ended(step.at, step.who)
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
        self.transcript.tick()
        if time.monotonic() >= self._status_due:
            self._status_due = time.monotonic() + LIVE_STATUS_INTERVAL_SECONDS
            _write_status(self.status(STATE_RUNNING))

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
            # False while the connection to OpenAI is away and being opened again.
            "connected": self.session is not None,
            "transcript": str(self.request.transcript),
            "source": self.request.source,
            "model": LIVE_MODEL,
            "languages": list(self.request.languages),
            "delay": self.request.delay,
            "who": self.request.who,
            "started_at": self.started.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.monotonic() - self.began, 1),
            "seconds_sent": round(sent, 1),
            "paragraphs": self.transcript.paragraphs,
            "cost_usd": round(cost_of(sent), 4),
            "last": self.transcript.last,
            "tail": self.transcript.tail,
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
    :func:`request_stop`, when the source ends (a file), or after the request's
    longest time. Its text is in the request's transcript file from the first
    paragraph on, and :func:`read_status` shows how it stands, once a second.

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
        _remove(stop_file)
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
            _remove(stop_file)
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
