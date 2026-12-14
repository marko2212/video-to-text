"""The live transcript: turns cut at pauses, a session with OpenAI, a growing file."""

import base64
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time

import pytest

import config
import db
import live
from exceptions import LiveError, OpenAIAccountError

RATE = config.LIVE_SAMPLE_RATE


def tone(seconds: float, level: float = 0.5) -> bytes:
    """A square wave of that loudness (share of full scale), mono 16-bit."""
    peak = int(level * 32767)
    cycle = struct.pack("<h", peak) * 20 + struct.pack("<h", -peak) * 20
    samples = int(seconds * RATE)
    return (cycle * (samples // 40 + 1))[: samples * 2]


def quiet(seconds: float) -> bytes:
    return bytes(int(seconds * RATE) * 2)


def speech(seconds: int, level: float = 0.5, room: float = 0.0) -> bytes:
    """Sound like somebody talking on and on: a breath in every second.

    Nine tenths of each second are loud and one tenth is as quiet as the room,
    too short to end a turn. A tone without any breath would be taken for the
    room's own noise after a few seconds, which is what a steady hum is.
    """
    breath = tone(0.1, room) if room else quiet(0.1)
    return (tone(0.9, level) + breath) * seconds


def loud(rms: int) -> float:
    """The share of full scale at which :func:`tone` has that loudness."""
    return rms / 32767


def audio_ms(steps: list[live.Step]) -> float:
    return sum(len(s.audio) for s in steps if s.kind == "audio") / 2 / RATE * 1000


def kinds(steps: list[live.Step]) -> list[str]:
    return [step.kind for step in steps]


class FakeSocket:
    """Answers like OpenAI's transcription session, without a network.

    Every commit gets ``input_audio_buffer.committed``, one delta and the
    final text at once; ``texts`` are the turns' texts in order.
    """

    def __init__(self, texts=None, refuse: dict | None = None, die_after: int = 0):
        self.sent: list[dict] = []
        self.closed = False
        self._texts = list(texts or [])
        self._refuse = refuse
        self._die_after = die_after
        self._inbox: queue.Queue = queue.Queue()
        self._items = 0

    def send(self, message: str) -> None:
        if self.closed:
            raise ConnectionResetError("closed")
        event = json.loads(message)
        self.sent.append(event)
        kind = event["type"]
        if kind == "session.update":
            self._inbox.put(self._refuse or {"type": "session.updated"})
        elif kind == "input_audio_buffer.commit":
            self._items += 1
            item = f"item_{id(self) % 1000}_{self._items}"
            text = self._texts.pop(0) if self._texts else f"the turn {self._items}"
            base = "conversation.item.input_audio_transcription"
            self._inbox.put({"type": "input_audio_buffer.committed", "item_id": item})
            self._inbox.put({"type": f"{base}.delta", "item_id": item, "delta": text})
            self._inbox.put(
                {"type": f"{base}.completed", "item_id": item, "transcript": text}
            )
            if self._die_after and self._items >= self._die_after:
                self._inbox.put(None)

    def recv(self, timeout: float | None = None) -> str:
        try:
            event = self._inbox.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        if event is None:
            self.closed = True
            raise ConnectionResetError("closed")
        return json.dumps(event)

    def close(self) -> None:
        self.closed = True
        self._inbox.put(None)

    def of(self, kind: str) -> list[dict]:
        return [event for event in self.sent if event["type"] == kind]


def connector(*sockets: FakeSocket):
    """A ``connect`` that hands out the given sockets in turn, and notes its calls."""
    waiting = list(sockets)
    calls: list[tuple[str, dict]] = []

    def connect(url: str, headers: dict) -> FakeSocket:
        calls.append((url, headers))
        return waiting.pop(0)

    connect.calls = calls
    return connect


def request(tmp_path, **changes) -> live.LiveRequest:
    values = {
        "api_key": "test-key",
        "source": config.LIVE_SOURCE_CAPTURE,
        "transcript": tmp_path / "out" / "live 2026-12-04 23-30-00.txt",
        "languages": ("sr", "en"),
    }
    return live.LiveRequest(**{**values, **changes})


TWO_TURNS = [quiet(0.5), tone(1.5), quiet(1.0), tone(1.5), quiet(1.0)]


# --- the pause detector ----------------------------------------------------


def test_silence_is_never_sent():
    detector = live.PauseDetector()

    assert detector.feed(quiet(5)) == []
    assert (detector.heard_ms, detector.sent_ms, detector.in_turn) == (5000, 0, False)


def test_speech_and_a_pause_make_one_turn_with_the_moment_before_it():
    detector = live.PauseDetector()

    steps = detector.feed(quiet(1) + tone(2) + quiet(1))

    assert kinds(steps) == ["start", "audio", "commit"]
    assert steps[0].at == 1.0
    # 400 ms kept from before the speech, the speech, and the pause that ended it.
    expected = config.LIVE_PREROLL_MS + 2000 + config.LIVE_PAUSE_MS
    assert audio_ms(steps) == expected
    assert detector.sent_ms == expected
    assert not detector.in_turn


def test_sound_arriving_in_small_pieces_gives_the_same_turn():
    whole = quiet(1) + tone(2) + quiet(1)
    detector = live.PauseDetector()
    steps = []
    for offset in range(0, len(whole), 1000):
        steps += detector.feed(whole[offset : offset + 1000])

    assert [k for k in kinds(steps) if k != "audio"] == ["start", "commit"]
    assert audio_ms(steps) == config.LIVE_PREROLL_MS + 2000 + config.LIVE_PAUSE_MS


def test_a_click_is_dropped_not_committed():
    detector = live.PauseDetector()

    steps = detector.feed(quiet(1) + tone(0.2) + quiet(1))

    assert kinds(steps) == ["start", "audio", "drop"]


def test_a_pause_of_under_a_second_does_not_end_the_turn():
    """At 700 ms a third of a real session's paragraphs were a word or two."""
    detector = live.PauseDetector()

    steps = detector.feed(tone(1) + quiet(0.9) + tone(1) + quiet(1.0))
    marks = [(s.kind, s.at) for s in steps if s.kind != "audio"]

    # One turn, and its commit says when the speech in it ended.
    assert marks == [("start", 0.0), ("commit", 2.9)]


def test_the_pause_that_ends_a_turn_can_be_set():
    """A speaker who stops to think got a paragraph for every half sentence."""
    thinking = tone(1) + quiet(1.5) + tone(1) + quiet(2.0)

    patient = live.PauseDetector(pause_ms=2000).feed(thinking)
    usual = live.PauseDetector().feed(thinking)
    quick = live.PauseDetector(pause_ms=500).feed(tone(1) + quiet(0.6) + tone(1))

    def marks(steps):
        return [(s.kind, s.at) for s in steps if s.kind != "audio"]

    assert marks(patient) == [("start", 0.0), ("commit", 3.5)]
    assert marks(usual) == [
        ("start", 0.0),
        ("commit", 1.0),
        ("start", 2.5),
        ("commit", 3.5),
    ]
    assert marks(quick) == [("start", 0.0), ("commit", 1.0), ("start", 1.6)]


def test_a_long_turn_ends_at_a_short_pause_whatever_pause_was_set():
    detector = live.PauseDetector(pause_ms=3000)

    steps = detector.feed(speech(config.LIVE_SOFT_TURN_SECONDS + 1) + quiet(0.3))

    assert [k for k in kinds(steps) if k != "audio"] == ["start", "commit"]


def test_a_long_turn_ends_at_a_short_pause():
    detector = live.PauseDetector()
    long_speech = speech(config.LIVE_SOFT_TURN_SECONDS + 1)

    steps = detector.feed(long_speech + quiet(0.3) + tone(1))

    # 0.3 s would not end a young turn; it ends one that is already long, and
    # the speech after it opens the next.
    assert [k for k in kinds(steps) if k != "audio"] == ["start", "commit", "start"]
    assert detector.in_turn


def test_speech_without_any_pause_is_cut_at_the_longest_turn():
    detector = live.PauseDetector()

    steps = detector.feed(speech(config.LIVE_MAX_TURN_SECONDS + 5))
    marks = [(s.kind, s.at) for s in steps if s.kind != "audio"]

    assert marks == [
        ("start", 0.0),
        # A commit says when its speech ended: the last tenth was a breath.
        ("commit", config.LIVE_MAX_TURN_SECONDS - 0.1),
        ("start", float(config.LIVE_MAX_TURN_SECONDS)),
    ]
    assert kinds(detector.flush()) == ["commit"]


def test_a_turn_that_ends_by_its_length_says_so():
    """The first whole meeting, 2026-12-07: three paragraphs in four ended inside
    a sentence, at the 15 s of a turn. Such a turn now says that its speaker had
    not stopped."""
    long_speech = speech(config.LIVE_SOFT_TURN_SECONDS + 1)

    def cuts(steps):
        return [step.cut for step in steps if step.kind == "commit"]

    # A short quiet ends the long turn (by its length); the pause ends the next.
    soft = live.PauseDetector(pause_ms=1500)
    assert cuts(soft.feed(long_speech + quiet(0.3) + tone(2) + quiet(1.5))) == [
        True,
        False,
    ]
    # Speech without any quiet is cut at the longest turn; the end of the sound
    # is no cut.
    longest = live.PauseDetector()
    assert cuts(longest.feed(speech(config.LIVE_MAX_TURN_SECONDS + 5))) == [True]
    assert cuts(longest.flush()) == [False]
    # A young turn ends only at the pause that is set.
    assert cuts(live.PauseDetector().feed(tone(2) + quiet(1))) == [False]


def test_the_end_of_the_sound_closes_the_open_turn():
    detector = live.PauseDetector()
    detector.feed(tone(1))

    assert kinds(detector.flush()) == ["commit"]
    assert detector.flush() == []


def test_a_humming_room_raises_the_bar_for_speech():
    detector = live.PauseDetector()
    assert detector.feed(tone(3, loud(150))) == []

    # Over the fixed threshold, but not twice as loud as the room.
    assert detector.feed(tone(1, loud(250))) == []
    assert kinds(detector.feed(tone(1, 0.5))) == ["start", "audio"]


def test_a_steady_hum_over_the_fixed_level_stops_counting_as_speech():
    """It was sent for ever in 30-second turns, at the full price."""
    detector = live.PauseDetector()

    steps = detector.feed(tone(60, loud(300)))

    # Nothing is known about the room at first, so the hum opens one turn; it
    # ends as soon as enough has been heard to call the hum the room.
    assert [k for k in kinds(steps) if k != "audio"] == ["start", "commit"]
    assert detector.sent_ms == config.LIVE_NOISE_WARMUP_MS + config.LIVE_PAUSE_MS
    assert not detector.in_turn
    # Somebody speaking over the hum is still heard.
    assert kinds(detector.feed(tone(1, 0.5))) == ["start", "audio"]


def test_quiet_speech_is_sent_and_does_not_become_the_room():
    """Speech under the bar used to be learned as the room and raised the bar."""
    detector = live.PauseDetector()
    assert detector.feed(tone(5, loud(150))) == []

    steps = detector.feed(speech(20, loud(400), room=loud(150)))

    assert kinds(steps)[0] == "start"
    assert audio_ms(steps) >= 20_000
    # After twenty seconds of it the room is still the hum: a sound between
    # the hum and that voice is speech, not noise.
    detector.feed(tone(1, loud(150)))
    assert not detector.in_turn
    assert kinds(detector.feed(tone(1, loud(350)))) == ["start", "audio"]


def test_sound_that_is_skipped_only_moves_the_clock():
    detector = live.PauseDetector()

    detector.skip(tone(2))

    assert (detector.heard_ms, detector.sent_ms, detector.in_turn) == (2000, 0, False)
    steps = detector.feed(quiet(0.5) + tone(1) + quiet(1))
    assert (steps[0].kind, steps[0].at) == ("start", 2.5)


# --- sound helpers -----------------------------------------------------------


def test_mix_adds_the_streams_and_pads_the_shorter():
    one = struct.pack("<3h", 1000, 2000, 30000)
    other = struct.pack("<2h", 500, -2000)

    assert struct.unpack("<3h", live.mix(one, other)) == (1500, 0, 30000)
    assert live.mix(b"", one) == one
    # The sum is clipped, not wrapped around.
    high = struct.pack("<h", 30000)
    assert struct.unpack("<h", live.mix(high, high)) == (32767,)


def steady(value: int, ms: int) -> bytes:
    """That many milliseconds of one sample value, as a device would deliver."""
    return struct.pack("<h", value) * (RATE * ms // 1000)


def samples(pcm: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(pcm) // 2}h", pcm)


def test_two_devices_are_mixed_by_what_each_has_delivered():
    """Piece by piece, the shorter piece was padded inside somebody's sentence."""
    aligner = live._Aligner(2, now=0.0)

    aligner.add(0, steady(1000, 300), 0.2)
    aligner.add(1, steady(10, 100), 0.2)
    out = aligner.take(0.2)
    aligner.add(0, steady(1000, 100), 0.4)
    aligner.add(1, steady(10, 300), 0.4)
    out += aligner.take(0.4)

    # 400 ms came from each device and 400 ms go on, not 600; and every
    # sample holds both devices: no hole of silence in either.
    assert len(samples(out)) == RATE * 400 // 1000
    assert set(samples(out)) == {1010}


def test_a_device_that_was_just_delivering_is_waited_for_then_given_up():
    aligner = live._Aligner(2, now=0.0)
    aligner.add(0, steady(1000, 200), 0.2)
    aligner.add(1, steady(10, 200), 0.2)
    assert set(samples(aligner.take(0.2))) == {1010}

    # The speakers (0) are late by one look: the microphone's sound waits.
    aligner.add(1, steady(10, 200), 0.4)
    assert aligner.take(0.4) == b""
    aligner.add(0, steady(1000, 400), 0.6)
    aligner.add(1, steady(10, 200), 0.6)
    assert samples(aligner.take(0.6)) == (1010,) * (RATE * 400 // 1000)

    # Then nothing plays any more: after a moment the microphone goes on alone.
    aligner.add(1, steady(10, 200), 0.8)
    assert aligner.take(0.8) == b""
    aligner.add(1, steady(10, 200), 1.0)
    assert samples(aligner.take(1.0)) == (10,) * (RATE * 400 // 1000)


def test_a_device_that_plays_nothing_from_the_start_is_not_waited_for():
    aligner = live._Aligner(2, now=0.0)

    aligner.add(1, steady(10, 200), 0.2)

    assert samples(aligner.take(0.2)) == (10,) * (RATE * 200 // 1000)


def test_silence_goes_on_for_the_time_that_passes():
    aligner = live._Aligner(1, now=10.0)

    assert aligner.take(10.2) == quiet(0.2)
    aligner.add(0, steady(500, 200), 10.4)
    assert samples(aligner.take(10.4)) == (500,) * (RATE * 200 // 1000)
    # Just after its last sound the device may only be late; then the silence
    # counts from that sound on, so no time is lost.
    assert aligner.take(10.6) == b""
    assert aligner.take(10.8) == quiet(0.4)


def test_a_device_whose_clock_runs_ahead_does_not_pile_up():
    aligner = live._Aligner(2, now=0.0)
    aligner.add(0, steady(1000, 2000), 0.2)
    aligner.add(1, steady(10, 200), 0.2)
    aligner.take(0.2)

    aligner.add(1, steady(10, 3000), 0.4)

    # Of the 1,800 ms the first device had left, the newest
    # LIVE_DEVICE_AHEAD_MS were kept.
    assert len(samples(aligner.take(0.4))) == RATE * config.LIVE_DEVICE_AHEAD_MS // 1000


def test_a_device_format_becomes_mono_at_the_live_rate():
    stereo_48k = b"".join(struct.pack("<2h", 8000, 8000) for _ in range(48000))

    mono = live._ToMono(48000, 2)(stereo_48k)

    samples = struct.unpack(f"<{len(mono) // 2}h", mono)
    assert abs(len(samples) - RATE) <= 2
    assert all(abs(sample - 8000) <= 1 for sample in samples[100:-100])


def test_only_the_front_pair_of_a_surround_device_is_used():
    frame = struct.pack("<6h", 6000, 2000, 30000, 30000, 30000, 30000)

    mono = live._ToMono(RATE, 6)(frame * 100)

    assert set(struct.unpack("<100h", mono)) == {4000}


# --- the session's first message ---------------------------------------------


def test_the_session_is_asked_for_live_transcription_without_turn_detection():
    update = live.session_update(("sr", "en"), ("Smart Scan",), "A sales call.", "low")

    listening = update["session"]["audio"]["input"]
    assert update["type"] == "session.update"
    assert update["session"]["type"] == "transcription"
    assert listening["format"] == {"type": "audio/pcm", "rate": RATE}
    assert listening["turn_detection"] is None
    assert listening["transcription"] == {
        "model": config.LIVE_MODEL,
        "languages": ["sr", "en"],
        "keywords": ["Smart Scan"],
        "prompt": "A sales call.",
        "delay": "low",
    }


def test_options_left_empty_are_not_sent():
    update = live.session_update()

    assert update["session"]["audio"]["input"]["transcription"] == {
        "model": config.LIVE_MODEL
    }


# --- the transcript ----------------------------------------------------------

_BASE = "conversation.item.input_audio_transcription"


def _committed(item: str) -> dict:
    return {"type": "input_audio_buffer.committed", "item_id": item}


def _completed(item: str, text: str) -> dict:
    return {"type": f"{_BASE}.completed", "item_id": item, "transcript": text}


def _delta(item: str, text: str) -> dict:
    return {"type": f"{_BASE}.delta", "item_id": item, "delta": text}


def test_paragraphs_are_written_in_the_order_the_turns_were_spoken(tmp_path):
    written = []
    transcript = live.LiveTranscript(tmp_path / "t.txt", written.append)
    for at in (5.0, 75.0, 3700.0):
        transcript.turn_started(at)
    for item in ("a", "b", "c"):
        transcript.handle(_committed(item))

    # The texts arrive last first; nothing may be written ahead of its turn.
    transcript.handle(_completed("c", "third"))
    transcript.handle(_completed("b", " second "))
    assert written == []
    assert transcript.unsettled == 3
    transcript.handle(_completed("a", "first"))

    assert written == ["(0:05) first", "(1:15) second", "(1:01:40) third"]
    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:05) first\n\n(1:15) second\n\n(1:01:40) third"
    )
    assert (transcript.paragraphs, transcript.last) == (3, "(1:01:40) third")
    assert transcript.unsettled == 0


def test_the_tail_is_the_words_of_turns_not_yet_final(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(0.0)

    transcript.handle(_delta("a", " Good"))
    transcript.handle(_delta("a", " evening"))
    assert transcript.tail == "Good evening"

    transcript.handle(_committed("a"))
    transcript.handle(_completed("a", "Good evening."))
    assert transcript.tail == ""


def test_an_empty_answer_writes_nothing_and_a_failed_turn_leaves_a_note(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    for at, item in ((1.0, "a"), (2.0, "b"), (3.0, "c")):
        transcript.turn_started(at)
        transcript.handle(_committed(item))

    transcript.handle(_completed("a", "  "))
    transcript.handle({"type": f"{_BASE}.failed", "item_id": "b"})
    transcript.handle(_completed("c", "said"))

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "⚠️ (0:02) OpenAI could not transcribe the speech at this moment.\n\n(0:03) said"
    )
    # The note stands for missing speech; it is not a paragraph of speech.
    assert transcript.paragraphs == 1


def test_the_end_writes_what_waited_behind_a_turn_without_text(tmp_path):
    """At Stop, finished text queued behind a silent turn was lost with the session."""
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    for at, item in ((1.0, "a"), (2.0, "b")):
        transcript.turn_started(at)
        transcript.handle(_committed(item))
    transcript.handle(_completed("b", "second"))
    transcript.turn_started(7.0)  # begun, its commit never acknowledged
    transcript.tick()
    assert transcript.paragraphs == 0

    transcript.settle()

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "⚠️ (0:01) No text came back for the speech at this moment.\n\n"
        "(0:02) second\n\n"
        "⚠️ (0:07) No text came back for the speech at this moment.\n"
    )
    assert (transcript.paragraphs, transcript.unsettled) == (1, 0)


def test_a_text_that_comes_after_the_others_went_ahead_is_still_written(
    tmp_path, monkeypatch
):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    for at, item in ((1.0, "a"), (2.0, "b")):
        transcript.turn_started(at)
        transcript.handle(_committed(item))
    transcript.handle(_completed("b", "second"))
    monkeypatch.setattr(live, "LIVE_ORDER_WAIT_SECONDS", 0)
    transcript.tick()

    transcript.handle(_completed("a", "first, late"))
    transcript.settle()

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:02) second\n\n(0:01) first, late\n"
    )


def test_a_refused_empty_commit_does_not_give_its_time_to_the_next_turn(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(1.0)
    transcript.turn_started(5.0)

    transcript.commit_refused()
    transcript.handle(_committed("a"))
    transcript.handle(_completed("a", "the second turn"))

    assert transcript.last == "(0:05) the second turn"
    assert transcript.unsettled == 0


def test_a_listener_that_fails_does_not_stop_the_transcript(tmp_path):
    """Its exception ended the thread that reads the session, for good."""
    heard = []

    def listener(line: str) -> None:
        heard.append(line)
        raise OSError("standard error is closed")

    transcript = live.LiveTranscript(tmp_path / "t.txt", listener)
    for at, item in ((1.0, "a"), (2.0, "b")):
        transcript.turn_started(at)
        transcript.handle(_committed(item))
        transcript.handle(_completed(item, f"said by {item}"))

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:01) said by a\n\n(0:02) said by b"
    )
    assert heard == ["(0:01) said by a"]  # it is not called again


def test_a_line_the_file_would_not_take_is_written_at_the_next_try(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    file = transcript.path
    transcript.path = tmp_path / "no such folder" / "t.txt"
    transcript.turn_started(1.0)
    transcript.handle(_committed("a"))
    transcript.handle(_completed("a", "kept in mind"))
    assert file.read_text("utf-8") == ""

    transcript.path = file
    transcript.tick()

    assert file.read_text("utf-8") == "(0:01) kept in mind"


def test_a_dropped_turn_leaves_no_start_and_no_tail(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(1.0)
    transcript.handle(_delta("click", "uh"))

    transcript.turn_dropped()
    transcript.turn_started(9.0)
    transcript.handle(_committed("a"))
    transcript.handle(_completed("a", "real speech"))

    assert transcript.tail == ""
    assert (tmp_path / "t.txt").read_text("utf-8") == "(0:09) real speech"


def test_a_turn_that_never_gets_its_text_stops_holding_the_others(
    tmp_path, monkeypatch
):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    for at, item in ((1.0, "a"), (2.0, "b")):
        transcript.turn_started(at)
        transcript.handle(_committed(item))
    transcript.handle(_completed("b", "second"))
    assert transcript.paragraphs == 0

    monkeypatch.setattr(live, "LIVE_ORDER_WAIT_SECONDS", 0)
    transcript.tick()

    assert (tmp_path / "t.txt").read_text("utf-8") == "(0:02) second"


def test_a_lost_connection_is_marked_and_what_waited_is_given_up(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    for at, item in ((1.0, "a"), (2.0, "b")):
        transcript.turn_started(at)
        transcript.handle(_committed(item))
    transcript.handle(_completed("a", "kept"))
    transcript.handle(_delta("b", "half a"))

    transcript.connection_lost(65.0)

    text = (tmp_path / "t.txt").read_text("utf-8")
    assert text.startswith("(0:01) kept\n\n⚠️ (1:05) The connection to OpenAI was lost")
    assert (transcript.unsettled, transcript.tail) == (0, "")


def test_serbian_cyrillic_is_written_in_latin_when_the_setting_says_so(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(0.0)
    transcript.handle(_committed("a"))

    transcript.handle(_completed("a", "Добро вече, почињемо састанак."))

    assert transcript.last == "(0:00) Dobro veče, počinjemo sastanak."


def test_the_script_chosen_in_settings_comes_before_what_env_says(tmp_path):
    """The tests' own ``.env`` says Latin; switched off on the page, it stays."""
    db.init_db()
    db.set_preference(config.PREFERENCE_SERBIAN_LATIN, config.PREFERENCE_OFF)
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(0.0)
    transcript.handle(_committed("a"))

    transcript.handle(_completed("a", "Добро вече, почињемо састанак."))

    assert transcript.last == "(0:00) Добро вече, почињемо састанак."


def test_a_mark_made_while_somebody_speaks_follows_what_they_said(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(10.0)
    transcript.mark(12.0, "the  price\nagreed")
    transcript.mark(12.5)
    # The turn that began before them has no text yet: they wait for it.
    assert transcript.path.read_text("utf-8") == ""

    transcript.turn_ended(13.0)
    transcript.handle(_committed("a"))
    transcript.turn_started(20.0)
    transcript.turn_ended(22.0)
    transcript.handle(_committed("b"))
    transcript.handle(_completed("b", "Something said later."))
    assert transcript.path.read_text("utf-8") == ""
    transcript.handle(_completed("a", "We agreed on it."))

    assert transcript.path.read_text("utf-8") == (
        "(0:10) We agreed on it.\n\n"
        "📌 (0:12) Marked: the price agreed\n\n"
        "📌 (0:12) Marked.\n\n"
        "(0:20) Something said later."
    )
    # A mark is not a paragraph of speech.
    assert transcript.paragraphs == 2


def test_a_mark_with_nothing_being_said_is_written_at_once(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")

    transcript.mark(75.0, "x" * 500)

    line = transcript.path.read_text("utf-8")
    assert line == f"📌 (1:15) Marked: {'x' * config.LIVE_MARK_MAX_CHARS}"
    assert transcript.paragraphs == 0


def test_the_end_keeps_a_mark_between_the_turns_it_was_made_between(tmp_path):
    """The first turn never gets its text; the mark still does not slip to the end."""
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(1.0)
    transcript.turn_ended(2.0)
    transcript.handle(_committed("a"))
    transcript.mark(3.0, "here")
    transcript.turn_started(4.0)
    transcript.turn_ended(5.0)
    transcript.handle(_committed("b"))
    transcript.handle(_completed("b", "Said after the mark."))
    transcript.turn_started(6.0)

    transcript.settle()

    assert transcript.path.read_text("utf-8") == (
        "⚠️ (0:01) No text came back for the speech at this moment.\n\n"
        "📌 (0:03) Marked: here\n\n"
        "(0:04) Said after the mark.\n\n"
        "⚠️ (0:06) No text came back for the speech at this moment.\n"
    )


def test_the_end_writes_a_mark_after_the_turn_it_was_made_in(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(1.0)
    transcript.mark(2.0)
    transcript.turn_ended(3.0)
    transcript.handle(_committed("a"))

    transcript.settle()

    assert transcript.path.read_text("utf-8") == (
        "⚠️ (0:01) No text came back for the speech at this moment.\n\n"
        "📌 (0:02) Marked.\n"
    )


def _spoken(
    transcript: live.LiveTranscript,
    began: float,
    ended: float,
    text: str,
    side: str = "",
    cut: bool = False,
) -> None:
    """One whole turn: its speech from ``began`` to ``ended``, its side, its text.

    ``cut``: it ended by its length, not by a pause.
    """
    transcript.turn_started(began)
    transcript.turn_ended(ended, side, cut)
    transcript.handle(_committed(f"at {began}"))
    transcript.handle(_completed(f"at {began}", text))


def test_a_word_or_two_soon_after_a_paragraph_continues_it(tmp_path):
    heard = []
    transcript = live.LiveTranscript(tmp_path / "t.txt", heard.append)

    _spoken(transcript, 10.0, 20.0, "We agreed on the budget.")
    _spoken(transcript, 22.0, 22.5, "Mm-hmm.")
    assert transcript.last == "(0:10) We agreed on the budget. Mm-hmm."
    _spoken(transcript, 24.0, 25.0, "Okay, yes.")
    _spoken(transcript, 26.0, 40.0, "Then the next point is the deadline.")

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:10) We agreed on the budget. Mm-hmm. Okay, yes.\n\n"
        "(0:26) Then the next point is the deadline."
    )
    assert transcript.paragraphs == 2
    assert transcript.last == "(0:26) Then the next point is the deadline."
    # Whoever listens hears turn by turn, each with its own moment.
    assert heard == [
        "(0:10) We agreed on the budget.",
        "(0:22) Mm-hmm.",
        "(0:24) Okay, yes.",
        "(0:26) Then the next point is the deadline.",
    ]


def test_what_follows_a_word_or_two_continues_it_and_long_turns_stay_apart(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")

    _spoken(transcript, 60.0, 60.5, "Okay.")
    _spoken(transcript, 62.0, 70.0, "Let us look at the numbers.")
    _spoken(transcript, 71.0, 80.0, "They are better than last month.")

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(1:00) Okay. Let us look at the numbers.\n\n"
        "(1:11) They are better than last month."
    )
    assert transcript.paragraphs == 2


def test_a_word_or_two_far_from_what_was_said_stands_alone(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    gap = config.LIVE_JOIN_GAP_SECONDS

    _spoken(transcript, 0.0, 10.0, "The first point is done.")
    _spoken(transcript, 10.0 + gap, 10.5 + gap, "Right.")  # as far as still joins
    _spoken(transcript, 11.0 + 2 * gap, 11.5 + 2 * gap, "Okay.")  # a moment too far
    _spoken(transcript, 12.0 + 3 * gap, 30.0 + 3 * gap, "And now the second one.")

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:00) The first point is done. Right.\n\n"
        "(0:19) Okay.\n\n"
        "(0:24) And now the second one."
    )
    assert transcript.paragraphs == 3


def test_three_words_are_a_paragraph_of_their_own(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")

    _spoken(transcript, 0.0, 10.0, "The first point is done.")
    _spoken(transcript, 11.0, 12.0, "Yes, of course.")
    _spoken(transcript, 13.0, 20.0, "And now the second one.")

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:00) The first point is done.\n\n"
        "(0:11) Yes, of course.\n\n"
        "(0:13) And now the second one."
    )


def test_a_turn_cut_by_its_length_goes_on_in_the_same_paragraph(tmp_path):
    """The first whole meeting, 2026-12-07: "…but some suppliers may have" was one
    paragraph and "Inventory on the west side…" the next, every 15 s."""
    heard = []
    transcript = live.LiveTranscript(tmp_path / "t.txt", heard.append, pause=1.5)

    _spoken(transcript, 0.0, 15.4, "We wanted to say that some may have", cut=True)
    _spoken(transcript, 15.8, 27.0, "Inventory on both sides of the country.", cut=True)
    # The same speaker again, but after a pause as long as the one that is set.
    _spoken(transcript, 28.5, 35.0, "A new thought after a real pause.")
    # A turn that ended at a pause is the end of its paragraph, as before.
    _spoken(transcript, 35.4, 40.0, "And one that follows at once.")

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:00) We wanted to say that some may have Inventory on both sides of "
        "the country.\n\n"
        "(0:28) A new thought after a real pause.\n\n"
        "(0:35) And one that follows at once."
    )
    assert transcript.paragraphs == 3
    # Whoever listens hears turn by turn, each with its own moment; the words
    # are the model's own, its capital letter included.
    assert heard[:2] == [
        "(0:00) We wanted to say that some may have",
        "(0:15) Inventory on both sides of the country.",
    ]


def test_the_pause_that_is_set_decides_whether_a_cut_turn_goes_on(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    assert transcript.pause == config.LIVE_PAUSE_MS / 1000

    _spoken(transcript, 0.0, 15.4, "The first part goes on and on", cut=True)
    _spoken(transcript, 16.6, 20.0, "Then this is another paragraph.", cut=True)
    # Changed while it listens: 1.2 s of quiet is now inside a paragraph.
    transcript.pause = 2.0
    _spoken(transcript, 21.2, 25.0, "And this one belongs to it.")

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:00) The first part goes on and on\n\n"
        "(0:16) Then this is another paragraph. And this one belongs to it."
    )


def test_the_other_side_does_not_go_on_in_a_cut_paragraph(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")

    _spoken(transcript, 0.0, 15.4, "They talk and talk and", config.LIVE_WHO_THEM, True)
    _spoken(transcript, 15.7, 18.0, "Let me stop you there.", config.LIVE_WHO_ME)
    _spoken(transcript, 18.3, 30.0, "and they talk on anyway.", config.LIVE_WHO_THEM)

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:00) Them: They talk and talk and\n\n"
        "(0:15) Me: Let me stop you there.\n\n"
        "(0:18) Them: and they talk on anyway."
    )


def test_a_long_paragraph_ends_where_a_sentence_does(tmp_path):
    """Somebody who speaks without a pause: the paragraph ends at the first full
    stop once it is LIVE_PARAGRAPH_SOFT_SECONDS long, inside a turn's text too."""
    assert config.LIVE_PARAGRAPH_SOFT_SECONDS == 30.0
    heard = []
    transcript = live.LiveTranscript(tmp_path / "t.txt", heard.append)

    _spoken(transcript, 0.0, 15.2, "one two three", cut=True)
    _spoken(transcript, 15.5, 30.7, "four. Five six", cut=True)  # too young to end
    # 31 s old now. This turn's text is 35 letters long and its second sentence
    # begins at the 14th, so 13/35 of its 14 s in: 31.0 + 5.2 = 36.2.
    _spoken(transcript, 31.0, 45.0, "seven eight. Nine ten eleven twelve", cut=True)
    _spoken(transcript, 45.3, 60.0, "thirteen fourteen.", cut=True)
    # 67.0 - 36.2 > 30, and the text so far ends a sentence: a new paragraph.
    _spoken(transcript, 60.3, 66.8, "fifteen sixteen.", cut=True)
    _spoken(transcript, 67.0, 80.0, "Seventeen eighteen nineteen", cut=True)

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:00) one two three four. Five six seven eight.\n\n"
        "(0:36) Nine ten eleven twelve thirteen fourteen. fifteen sixteen.\n\n"
        "(1:07) Seventeen eighteen nineteen"
    )
    assert transcript.paragraphs == 3
    assert transcript.last == "(1:07) Seventeen eighteen nineteen"
    assert heard[2:4] == ["(0:31) seven eight.", "(0:36) Nine ten eleven twelve"]


def test_a_paragraph_without_full_stops_ends_at_its_longest(tmp_path):
    assert config.LIVE_PARAGRAPH_MAX_SECONDS == 90.0
    transcript = live.LiveTranscript(tmp_path / "t.txt")

    for index in range(8):
        began = index * 15.3
        _spoken(transcript, began, began + 15.0, f"part {index} of it", cut=True)

    # The turn that begins at 91.8 s is the first after the longest paragraph.
    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:00) part 0 of it part 1 of it part 2 of it part 3 of it part 4 of it "
        "part 5 of it\n\n"
        "(1:31) part 6 of it part 7 of it"
    )


@pytest.mark.parametrize(
    ("text", "second"),
    [
        ("It is done. Then we left", "Then we left"),
        ("Is it done? Yes, it is.", "Yes, it is."),
        ('He said "go." Then we went', "Then we went"),
        ("Wait... Then it came", "Then it came"),
        ("Dobro je. Šta dalje", "Šta dalje"),
        ("Добро је. Шта даље", "Шта даље"),
        ("Dr. Jones said yes. And we left", "And we left"),
        ("It is in U.S. Dollars now. Good", "Good"),
        # No second sentence: the mark is followed by a small letter, or by
        # nothing, or belongs to an abbreviation.
        ("is it done? yes", ""),
        ("no full stop in here", ""),
        ("It ends here.", ""),
        ("Ask J. Smith about it", ""),
    ],
)
def test_where_the_second_sentence_of_a_text_begins(text, second):
    found = live.sentence_break(text)

    assert (text[found:] if found else "") == second


def test_whether_a_text_ends_where_a_sentence_does():
    for whole in ("Done.", "Is it? ", 'He said "go."', "Wait…", "Stop!", "Крај."):
        assert live.ends_sentence(whole), whole
    for open_ in ("and then", "", "the price is", "in the U.S.", "ask Dr.", "one,"):
        assert not live.ends_sentence(open_), open_


def test_nothing_is_joined_across_a_note_or_onto_a_text_that_came_late(
    tmp_path, monkeypatch
):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    _spoken(transcript, 0.0, 10.0, "The first point is done.")
    transcript.connection_lost(11.0)
    _spoken(transcript, 12.0, 12.5, "Okay.")
    # A turn whose text comes after the next one's was written ahead of it.
    transcript.turn_started(30.0)
    transcript.turn_ended(40.0)
    transcript.handle(_committed("late"))
    _spoken(transcript, 41.0, 50.0, "The second one is open.")
    monkeypatch.setattr(live, "LIVE_ORDER_WAIT_SECONDS", 0)
    transcript.tick()
    transcript.handle(_completed("late", "This was said before it."))
    _spoken(transcript, 51.0, 51.5, "Right.")

    assert (tmp_path / "t.txt").read_text("utf-8").split("\n\n") == [
        "(0:00) The first point is done.",
        "⚠️ (0:11) The connection to OpenAI was lost here; some speech around "
        "this moment may be missing.",
        "(0:12) Okay.",
        "(0:41) The second one is open.",
        "(0:30) This was said before it.",
        "(0:51) Right.",
    ]


def test_the_end_joins_what_waited_and_ends_the_file_with_one_line_end(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    transcript.turn_started(1.0)
    transcript.handle(_committed("silent"))
    _spoken(transcript, 2.0, 9.0, "The first point is done.")
    _spoken(transcript, 10.0, 10.5, "Okay.")
    assert transcript.paragraphs == 0  # both wait behind the turn without text

    transcript.settle()
    transcript.settle()  # a failed session is finished twice

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "⚠️ (0:01) No text came back for the speech at this moment.\n\n"
        "(0:02) The first point is done. Okay.\n"
    )
    assert transcript.paragraphs == 1


def test_a_session_in_which_nothing_was_written_leaves_its_file_empty(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")

    transcript.settle()

    assert (tmp_path / "t.txt").read_text("utf-8") == ""


def test_joined_words_the_file_would_not_take_are_written_in_their_place(tmp_path):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    file = transcript.path
    transcript.path = tmp_path / "no such folder" / "t.txt"
    _spoken(transcript, 1.0, 5.0, "This is kept in mind.")
    _spoken(transcript, 6.0, 6.5, "Okay.")
    _spoken(transcript, 20.0, 25.0, "And this as well.")

    transcript.path = file
    transcript.tick()

    assert file.read_text("utf-8") == (
        "(0:01) This is kept in mind. Okay.\n\n(0:20) And this as well."
    )


# --- who speaks --------------------------------------------------------------


def heard(them: bytes = b"", me: bytes = b"") -> live.Sound:
    """Sound of the two devices: what the speakers played, what the microphone heard."""
    length = max(len(them), len(me))
    them, me = them.ljust(length, b"\0"), me.ljust(length, b"\0")
    sound = live.Sound(live.mix(them, me))
    sound.sides = (them, me)
    return sound


def fed(detector: live.PauseDetector, *sounds: bytes) -> list[live.Step]:
    """Feed the pieces one by one (joined with ``+`` they would forget their sides).

    Neighbouring pieces of sound to send are joined, as within one piece.
    """
    steps: list[live.Step] = []
    for sound in sounds:
        for step in detector.feed(sound):
            if step.kind == "audio" and steps and steps[-1].kind == "audio":
                steps[-1] = live.Step("audio", audio=steps[-1].audio + step.audio)
            else:
                steps.append(step)
    return steps


def audio_of(steps: list[live.Step]) -> bytes:
    return b"".join(step.audio for step in steps if step.kind == "audio")


def who(steps: list[live.Step]) -> list[str]:
    return [step.who for step in steps if step.kind == "commit"]


def test_who_spoke_is_told_from_which_device_was_loud():
    detector = live.PauseDetector()

    steps = fed(
        detector,
        heard(them=tone(2)),
        heard(them=quiet(1.5)),
        heard(me=tone(2)),
        heard(me=quiet(1.5)),
    )

    assert kinds(steps) == ["start", "audio", "commit", "start", "audio", "commit"]
    assert who(steps) == [config.LIVE_WHO_THEM, config.LIVE_WHO_ME]


def test_the_speakers_decide_when_the_microphone_hears_them_too():
    """Without a headset the microphone hears the call as well as the owner."""
    detector = live.PauseDetector()

    steps = fed(detector, heard(them=tone(2), me=tone(2, 0.3)), heard(me=quiet(1.5)))

    assert who(steps) == [config.LIVE_WHO_THEM]


def test_the_turn_ends_where_the_other_side_takes_over_without_a_pause():
    """An answer right after the question was one paragraph with it."""
    detector = live.PauseDetector()
    # A second each: a longer tone without a breath would become the room.
    question, answer = tone(1, 0.5), tone(1, 0.4)

    steps = fed(detector, heard(them=question), heard(me=answer), heard(me=quiet(1.5)))

    assert kinds(steps) == ["start", "audio", "commit", "start", "audio", "commit"]
    assert who(steps) == [config.LIVE_WHO_THEM, config.LIVE_WHO_ME]
    # The question's turn holds the question and not the first word of the
    # answer: those frames were held back until it was clear whose they are.
    assert audio_of(steps[:3]) == question
    assert audio_of(steps[3:]) == answer + quiet(config.LIVE_PAUSE_MS / 1000)
    # It ended where its own speech did; the answer begins there.
    assert (steps[2].at, steps[3].at, steps[5].at) == (1.0, 1.0, 2.0)
    assert detector.sent_ms == 2000 + config.LIVE_PAUSE_MS


def test_the_others_take_over_also_while_the_microphone_still_hears_something():
    detector = live.PauseDetector()

    steps = fed(
        detector,
        heard(me=tone(1)),
        heard(them=tone(2), me=tone(2, 0.3)),
        heard(me=quiet(1.5)),
    )

    assert who(steps) == [config.LIVE_WHO_ME, config.LIVE_WHO_THEM]
    assert (steps[2].at, steps[3].at) == (1.0, 1.0)


def test_a_short_sound_from_the_other_side_does_not_end_the_turn():
    """A cough or a key pressed while the others speak is not an answer."""
    detector = live.PauseDetector()
    short = config.LIVE_WHO_SWITCH_MS / 1000 - 0.1
    pieces = [tone(1), tone(short, 0.4), tone(1)]

    steps = fed(
        detector,
        heard(them=pieces[0]),
        heard(me=pieces[1]),
        heard(them=pieces[2]),
        heard(me=quiet(1.5)),
    )

    assert kinds(steps) == ["start", "audio", "commit"]
    assert who(steps) == [config.LIVE_WHO_THEM]
    # What was held back went on in its place, nothing lost and nothing moved.
    assert audio_of(steps) == b"".join(pieces) + quiet(config.LIVE_PAUSE_MS / 1000)


def test_a_turn_of_both_sides_in_short_turns_says_both():
    detector = live.PauseDetector()
    piece = config.LIVE_WHO_SWITCH_MS / 1000 - 0.1

    steps = fed(
        detector,
        *[heard(me=tone(piece)), heard(them=tone(piece))] * 4,
        heard(me=quiet(1.5)),
    )

    assert who(steps) == [config.LIVE_WHO_BOTH]


def test_a_few_frames_of_the_other_side_do_not_change_whose_turn_it_was():
    detector = live.PauseDetector()

    steps = fed(
        detector,
        heard(them=tone(2)),
        heard(me=tone(0.2)),
        heard(them=tone(1)),
        heard(me=quiet(1.5)),
    )

    # 200 ms of 3.2 s: under the share that would make it "both".
    assert who(steps) == [config.LIVE_WHO_THEM]


def test_a_click_before_the_other_side_speaks_is_dropped_not_named():
    detector = live.PauseDetector()

    steps = fed(
        detector, heard(me=tone(0.2)), heard(them=tone(2)), heard(me=quiet(1.5))
    )

    assert kinds(steps) == ["start", "audio", "drop", "start", "audio", "commit"]
    assert who(steps) == [config.LIVE_WHO_THEM]


def test_what_was_held_back_is_sent_when_the_sound_ends():
    detector = live.PauseDetector()

    steps = fed(detector, heard(them=tone(1)), heard(me=tone(0.2)))
    steps += detector.flush()

    assert kinds(steps) == ["start", "audio", "audio", "commit"]
    assert audio_ms(steps) == 1200
    assert steps[-1].at == 1.2


def test_what_was_held_back_is_forgotten_with_a_session_that_is_gone():
    detector = live.PauseDetector()
    fed(detector, heard(them=tone(1)), heard(me=tone(0.2)))

    detector.abandon()
    steps = fed(detector, heard(them=quiet(0.5)), heard(them=tone(1)))
    steps += detector.flush()

    # A new turn from the new speech only: nothing of the old one is sent late.
    assert kinds(steps) == ["start", "audio", "commit"]
    assert audio_ms(steps) == config.LIVE_PREROLL_MS + 1000

    fed(detector, heard(them=tone(1)), heard(me=tone(0.2)))
    detector.skip(heard(me=tone(0.3)))
    assert detector.flush()[0].kind == "commit"


def test_sound_of_one_device_names_nobody_and_ends_only_at_a_pause():
    steps = live.PauseDetector().feed(tone(2) + quiet(1.5))

    assert who(steps) == [""]

    # Told not to tell them apart, it does not, whatever the sound says.
    off = live.PauseDetector(who=False)
    steps = fed(off, heard(them=tone(2)), heard(me=tone(2)), heard(me=quiet(1.5)))

    assert kinds(steps) == ["start", "audio", "commit"]
    assert who(steps) == [""]


def test_sound_that_was_skipped_does_not_lend_its_side_to_what_follows():
    """While the connection is away: the next turn must not be judged by old sound."""
    detector = live.PauseDetector()

    detector.skip(heard(me=tone(1)))
    steps = fed(detector, heard(them=tone(1)), heard(them=quiet(1.5)))

    assert who(steps) == [config.LIVE_WHO_THEM]
    assert steps[0].at == 1.0


def test_sides_cut_into_small_pieces_give_the_same_turns():
    pieces = [heard(them=tone(2)), heard(me=tone(2)), heard(me=quiet(1.5))]
    whole = fed(live.PauseDetector(), *pieces)
    small = []
    detector = live.PauseDetector()
    step = 3_000  # not a whole frame
    for piece in pieces:
        for offset in range(0, len(piece), step):
            small += detector.feed(
                heard(
                    them=piece.sides[0][offset : offset + step],
                    me=piece.sides[1][offset : offset + step],
                )
            )

    assert [(s.kind, s.at, s.who) for s in small if s.kind != "audio"] == [
        (s.kind, s.at, s.who) for s in whole if s.kind != "audio"
    ]
    assert audio_of(small) == audio_of(whole)


def test_the_mix_still_says_what_each_device_gave():
    aligner = live._Aligner(2, now=0.0)

    aligner.add(0, steady(1000, 200), 0.2)
    aligner.add(1, steady(10, 200), 0.2)
    out = aligner.take(0.2)

    assert set(samples(out)) == {1010}
    assert out.sides == (steady(1000, 200), steady(10, 200))

    # Nothing plays: the speakers' share of what the microphone heard is silence.
    aligner.add(1, steady(10, 200), 1.0)
    alone = aligner.take(1.0)

    assert alone.sides == (bytes(len(alone)), steady(10, 200))


def test_a_paragraph_says_who_spoke_and_an_answer_is_not_joined_to_the_question(
    tmp_path,
):
    """Joined by the rule for short turns, "Yes." read as said by whoever asked."""
    heard_lines = []
    transcript = live.LiveTranscript(tmp_path / "t.txt", heard_lines.append)

    _spoken(transcript, 10.0, 14.0, "Can you do ten percent off?", config.LIVE_WHO_THEM)
    _spoken(transcript, 14.3, 14.8, "Yes.", config.LIVE_WHO_ME)
    _spoken(transcript, 15.5, 16.0, "Of course.", config.LIVE_WHO_ME)
    _spoken(transcript, 17.0, 19.0, "Great, thank you all.", config.LIVE_WHO_BOTH)
    _spoken(transcript, 30.0, 33.0, "Somebody said this.")

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:10) Them: Can you do ten percent off?\n\n"
        "(0:14) Me: Yes. Of course.\n\n"
        "(0:17) Both: Great, thank you all.\n\n"
        "(0:30) Somebody said this."
    )
    # Whoever listens hears each turn with its time and its side.
    assert heard_lines[1:3] == ["(0:14) Me: Yes.", "(0:15) Me: Of course."]
    assert transcript.paragraphs == 4


def test_a_text_that_comes_late_still_says_who_spoke(tmp_path, monkeypatch):
    transcript = live.LiveTranscript(tmp_path / "t.txt")
    for at, item, side in (
        (1.0, "a", config.LIVE_WHO_ME),
        (2.0, "b", config.LIVE_WHO_THEM),
    ):
        transcript.turn_started(at)
        transcript.turn_ended(at + 0.5, side)
        transcript.handle(_committed(item))
    transcript.handle(_completed("b", "second came first"))
    monkeypatch.setattr(live, "LIVE_ORDER_WAIT_SECONDS", 0)
    transcript.tick()

    transcript.handle(_completed("a", "first, late"))
    transcript.settle()

    assert (tmp_path / "t.txt").read_text("utf-8") == (
        "(0:02) Them: second came first\n\n(0:01) Me: first, late\n"
    )


def test_a_session_marks_who_spoke_unless_told_not_to(tmp_path):
    chunks = [heard(them=tone(1.5)), heard(me=tone(1.5)), heard(me=quiet(1.5))]
    texts = ["Can you do ten percent off?", "Yes, we can do that."]
    ask = request(tmp_path)

    result = live.run(ask, chunks=iter(chunks), connect=connector(FakeSocket(texts)))

    assert ask.transcript.read_text("utf-8") == (
        "(0:00) Them: Can you do ten percent off?\n\n(0:01) Me: Yes, we can do that.\n"
    )
    assert result.paragraphs == 2
    assert live.read_status()["who"] is True

    plain = request(tmp_path, who=False, transcript=tmp_path / "plain.txt")
    socket = FakeSocket(["All of it in one."])

    live.run(plain, chunks=iter(chunks), connect=connector(socket))

    assert plain.transcript.read_text("utf-8") == "(0:00) All of it in one.\n"
    assert len(socket.of("input_audio_buffer.commit")) == 1
    assert live.read_status()["who"] is False


def test_what_a_session_starts_with_is_settings_over_env_over_the_apps_own(
    monkeypatch,
):
    def chosen() -> tuple:
        now = live.chosen_settings()
        return now.languages, now.delay, now.who, now.quiet_stop_minutes, now.window

    db.init_db()
    assert chosen() == ((), "low", True, 10.0, True)
    assert live.chosen_settings().paragraph_pause == 1.0

    monkeypatch.setenv("LIVE_LANGUAGES", "de, EN")
    monkeypatch.setenv("LIVE_DELAY", "high")
    monkeypatch.setenv("LIVE_WHO", "false")
    monkeypatch.setenv("LIVE_QUIET_STOP_MINUTES", "0")
    monkeypatch.setenv("LIVE_WINDOW", "false")
    monkeypatch.setenv("LIVE_PARAGRAPH_PAUSE", "2.5")
    config.get_settings.cache_clear()
    assert chosen() == (("de", "en"), "high", False, 0.0, False)
    assert live.chosen_settings().paragraph_pause == 2.5

    db.set_preference(live.PREFERENCE_LANGUAGES, "mk")
    db.set_preference(live.PREFERENCE_DELAY, "medium")
    db.set_preference(live.PREFERENCE_WHO, live.WHO_ON)
    db.set_preference(live.PREFERENCE_QUIET_STOP, "15")
    db.set_preference(live.PREFERENCE_WINDOW, live.WINDOW_ON)
    db.set_preference(live.PREFERENCE_PARAGRAPH_PAUSE, "3")
    assert chosen() == (("mk",), "medium", True, 15.0, True)
    assert live.chosen_settings().paragraph_pause == 3.0
    # A pause the app does not take is passed over, like any other such value.
    for not_a_pause in ("soon", "0.1", "9", "nan", ""):
        db.set_preference(live.PREFERENCE_PARAGRAPH_PAUSE, not_a_pause)
        assert live.chosen_settings().paragraph_pause == 2.5

    # "Any language" is a choice; what is no longer valid is passed over.
    db.set_preference(live.PREFERENCE_LANGUAGES, "")
    db.set_preference(live.PREFERENCE_DELAY, "a level since removed")
    db.set_preference(live.PREFERENCE_WHO, "perhaps")
    db.set_preference(live.PREFERENCE_WINDOW, "perhaps")
    for not_minutes in ("soon", "-3", "nan", "inf", ""):
        db.set_preference(live.PREFERENCE_QUIET_STOP, not_minutes)
        assert chosen() == ((), "high", False, 0.0, False)
    db.set_preference(live.PREFERENCE_LANGUAGES, "mk, xx")
    assert live.chosen_settings().languages == ("de", "en")


def test_the_names_are_those_of_settings_and_until_then_those_of_env(monkeypatch):
    """The owner, 2026-12-08: "put the names field back in Settings"."""
    db.init_db()
    assert live.chosen_settings().keywords == ()

    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan, Teams")
    config.get_settings.cache_clear()
    assert live.chosen_settings().keywords == ("Smart Scan", "Teams")

    # What the Settings box keeps comes first, as with every other setting.
    db.set_preference(live.PREFERENCE_KEYWORDS, "Contoso, Skopje")
    assert live.chosen_settings().keywords == ("Contoso", "Skopje")
    # Emptied there is a choice too: no names, whatever `.env` gives.
    db.set_preference(live.PREFERENCE_KEYWORDS, "")
    assert live.chosen_settings().keywords == ()
    # The switch that once hid the field is not read.
    db.set_preference(live.PREFERENCE_KEYWORDS, "Contoso")
    for switch in (config.PREFERENCE_ON, config.PREFERENCE_OFF):
        db.set_preference("live_keywords_shown", switch)
        assert live.chosen_settings().keywords == ("Contoso",)


def test_names_are_read_as_they_are_typed():
    typed = " Smart Scan;Teams\nContoso ,, teams,\r\nSkopje, Smart Scan "

    assert live.typed_keywords(typed) == ("Smart Scan", "Teams", "Contoso", "Skopje")
    assert live.typed_keywords(" , ;\n") == ()


def test_the_small_window_has_mark_only_once_settings_gives_it():
    """The owner, 2026-12-06: Mark in the small window is "unticked by default"."""
    db.init_db()
    assert not live.chosen_settings().window_mark
    db.set_preference(live.PREFERENCE_WINDOW_MARK, live.WINDOW_ON)
    assert live.chosen_settings().window_mark
    db.set_preference(live.PREFERENCE_WINDOW_MARK, live.WINDOW_OFF)
    assert not live.chosen_settings().window_mark
    db.set_preference(live.PREFERENCE_WINDOW_MARK, "maybe")
    assert not live.chosen_settings().window_mark
    # Settings made without a word on Mark have none either.
    made = live.ChosenSettings(
        languages=(),
        delay="low",
        who=True,
        quiet_stop_minutes=10.0,
        window=True,
        paragraph_pause=1.0,
    )
    assert not made.window_mark
    # Nor a shortcut; and they are left out of screen captures.
    assert (made.window_private, made.window_hotkey) == (True, "")


def test_the_small_window_is_kept_out_of_captures_and_has_a_shortcut_until_told():
    """The owner, 2026-12-07: a switch for what a screenshot does not catch, and
    a shortcut that hides the window and shows it again."""
    db.init_db()
    chosen = live.chosen_settings()
    assert chosen.window_private
    assert config.LIVE_WINDOW_HOTKEY == "ctrl+shift+space"
    assert chosen.window_hotkey == "Ctrl+Shift+Space"

    db.set_preference(live.PREFERENCE_WINDOW_PRIVATE, live.WINDOW_OFF)
    db.set_preference(live.PREFERENCE_WINDOW_HOTKEY, "alt + f9")
    chosen = live.chosen_settings()
    assert not chosen.window_private
    assert chosen.window_hotkey == "Alt+F9"

    # Anything but "off" keeps the window out of captures.
    db.set_preference(live.PREFERENCE_WINDOW_PRIVATE, "perhaps")
    assert live.chosen_settings().window_private
    # Stored empty: no shortcut. Stored as what is none: the app's own.
    db.set_preference(live.PREFERENCE_WINDOW_HOTKEY, "")
    assert live.chosen_settings().window_hotkey == ""
    db.set_preference(live.PREFERENCE_WINDOW_HOTKEY, "banana")
    assert live.chosen_settings().window_hotkey == "Ctrl+Shift+Space"


# --- a whole session ---------------------------------------------------------


def test_a_session_writes_what_was_said_and_says_what_it_cost(tmp_path):
    socket = FakeSocket(["Dobro veče svima.", "The budget is forty-two thousand."])
    connect = connector(socket)
    heard = []
    ask = request(tmp_path, keywords=("Smart Scan",), delay="low")

    result = live.run(
        ask, chunks=iter(TWO_TURNS), connect=connect, on_paragraph=heard.append
    )

    assert heard == [
        "(0:00) Dobro veče svima.",
        "(0:03) The budget is forty-two thousand.",
    ]
    assert ask.transcript.read_text("utf-8") == "\n\n".join(heard) + "\n"
    # The first turn has the whole pre-roll before it; the second only the
    # quiet that was left of its second after the pause that ended the first.
    first = config.LIVE_PREROLL_MS + 1500 + config.LIVE_PAUSE_MS
    second = (1000 - config.LIVE_PAUSE_MS) + 1500 + config.LIVE_PAUSE_MS
    sent = (first + second) / 1000
    assert result.state == live.STATE_DONE
    assert result.transcript == str(ask.transcript)
    assert result.paragraphs == 2
    assert result.seconds_sent == sent
    assert result.cost_usd == round(sent / 60 * config.LIVE_PRICE_PER_MINUTE, 4)

    # What went to OpenAI: the key in a header only, the settings first, then
    # the sound of the two turns in pieces of at most 200 ms, each committed.
    assert connect.calls == [(config.LIVE_WS_URL, {"Authorization": "Bearer test-key"})]
    assert socket.sent[0] == live.session_update(
        ("sr", "en"), ("Smart Scan",), "", "low"
    )
    pieces = [
        base64.b64decode(e["audio"]) for e in socket.of("input_audio_buffer.append")
    ]
    assert sum(map(len, pieces)) / 2 / RATE == sent
    assert max(map(len, pieces)) <= RATE * 2 * config.LIVE_CHUNK_MS // 1000
    assert len(socket.of("input_audio_buffer.commit")) == 2
    assert "test-key" not in json.dumps(socket.sent)
    assert socket.closed


def test_a_word_after_a_long_turn_is_joined_by_when_that_turn_ended(tmp_path):
    """Measured from where the long turn began, the word would be too far away."""
    heard = []
    # Five seconds of speech, a pause of a second and a half, one word.
    chunks = [quiet(0.5), speech(5), quiet(1.5), tone(1.0), quiet(1.0)]
    socket = FakeSocket(["We agreed on the budget.", "Okay."])
    ask = request(tmp_path)

    result = live.run(
        ask, chunks=iter(chunks), connect=connector(socket), on_paragraph=heard.append
    )

    assert (
        ask.transcript.read_text("utf-8") == "(0:00) We agreed on the budget. Okay.\n"
    )
    assert heard == ["(0:00) We agreed on the budget.", "(0:07) Okay."]
    assert result.paragraphs == 1
    assert len(socket.of("input_audio_buffer.commit")) == 2


def test_a_finished_session_leaves_its_status_and_frees_the_lock(tmp_path):
    ask = request(tmp_path)

    live.run(ask, chunks=iter(TWO_TURNS), connect=connector(FakeSocket()))

    status = live.read_status()
    assert status["state"] == live.STATE_DONE
    assert status["transcript"] == str(ask.transcript)
    assert status["paragraphs"] == 2
    assert status["last"] == "(0:03) the turn 2"
    assert (status["languages"], status["delay"]) == (["sr", "en"], "")
    assert (status["paragraph_pause"], status["paused"]) == (1.0, False)
    assert status["model"] == config.LIVE_MODEL
    assert not live.is_running()
    assert not live.request_stop()
    # Nothing can be asked of a session that is over.
    assert not live.request_pause() and not live.request_resume()
    assert not live.request_mark("too late")
    assert live.set_paused(True) is None and not live.pause_asked()


def test_nothing_is_running_before_the_first_session():
    assert not live.is_running()
    assert live.read_status() is None
    assert not live.request_stop()


def test_another_process_can_see_a_session_and_stop_it(tmp_path):
    seen = {}

    def room():
        for count in range(10_000):
            if count == 5:
                seen["running"] = live.is_running()
                seen["status"] = live.read_status()
                seen["asked"] = live.request_stop()
            yield quiet(0.2)

    result = live.run(request(tmp_path), chunks=room(), connect=connector(FakeSocket()))

    assert seen["running"] and seen["asked"]
    assert seen["status"]["state"] == live.STATE_RUNNING
    assert result.state == live.STATE_STOPPED
    assert result.seconds_sent == 0
    assert not (
        config.get_settings().live_state_dir / config.LIVE_STOP_FILENAME
    ).exists()


def test_a_stop_event_ends_the_session_and_keeps_the_open_turn(tmp_path):
    stop = threading.Event()

    def speaker():
        yield quiet(0.5)
        yield tone(1.0)
        stop.set()
        yield tone(1.0)

    ask = request(tmp_path)
    result = live.run(
        ask, stop=stop, chunks=speaker(), connect=connector(FakeSocket(["Said."]))
    )

    assert result.state == live.STATE_STOPPED
    assert ask.transcript.read_text("utf-8") == "(0:00) Said.\n"


def test_a_session_stops_by_itself_after_its_longest_time(tmp_path):
    ask = request(tmp_path, max_minutes=1e-9)

    result = live.run(ask, chunks=iter(TWO_TURNS), connect=connector(FakeSocket()))

    assert result.state == live.STATE_STOPPED
    assert "minutes" in result.message
    assert result.paragraphs == 0


def test_only_one_session_runs_at_a_time(tmp_path):
    with live._only_session(), pytest.raises(LiveError, match="already running"):
        live.run(request(tmp_path), chunks=iter([]), connect=connector(FakeSocket()))


def test_a_refused_key_ends_before_anything_is_written(tmp_path):
    refusal = {"type": "error", "error": {"code": "invalid_api_key", "message": "no"}}
    ask = request(tmp_path)

    with pytest.raises(OpenAIAccountError, match="API key"):
        live.run(
            ask, chunks=iter(TWO_TURNS), connect=connector(FakeSocket(refuse=refusal))
        )

    assert not ask.transcript.exists()
    assert not live.is_running()


def test_settings_the_api_refuses_are_reported_in_its_words(tmp_path):
    refusal = {
        "type": "error",
        "error": {"code": "invalid_value", "message": "Invalid value: 'xx'."},
    }

    with pytest.raises(LiveError, match="Invalid value: 'xx'"):
        live.run(
            request(tmp_path),
            chunks=iter(TWO_TURNS),
            connect=connector(FakeSocket(refuse=refusal)),
        )


def test_an_unreachable_server_is_said_plainly(tmp_path):
    def connect(url, headers):
        raise OSError("getaddrinfo failed")

    with pytest.raises(LiveError, match="Cannot reach OpenAI"):
        live.run(request(tmp_path), chunks=iter(TWO_TURNS), connect=connect)


def test_a_lost_connection_is_opened_again_and_the_place_is_marked(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(live, "LIVE_RECONNECT_WAIT_SECONDS", 0)
    first, second = FakeSocket(["before"], die_after=1), FakeSocket(["after"])
    connect = connector(first, second)
    ask = request(tmp_path)

    def meeting():
        yield from [quiet(0.5), tone(1.5), quiet(1.0)]
        # Give the reader a moment to meet the closed socket.
        for _ in range(50):
            if first.closed:
                break
            threading.Event().wait(0.02)
        yield from [quiet(0.4), tone(1.5), quiet(1.0)]

    result = live.run(ask, chunks=meeting(), connect=connect)

    text = ask.transcript.read_text("utf-8")
    assert result.state == live.STATE_DONE
    assert len(connect.calls) == 2
    assert text.startswith("(0:00) before\n\n⚠️ (0:0")
    assert text.endswith("(0:03) after\n")
    # The new session was set up like the first one.
    assert second.sent[0] == first.sent[0]


def _until_closed(socket: FakeSocket) -> None:
    """Give the session's reader a moment to meet the closed socket."""
    for _ in range(100):
        if socket.closed:
            return
        threading.Event().wait(0.02)


def test_the_session_goes_on_while_the_connection_is_away(tmp_path, monkeypatch):
    """Reconnecting blocked the loop, and gave up after about 15 seconds."""
    monkeypatch.setattr(live, "LIVE_RECONNECT_WAIT_SECONDS", 0)
    monkeypatch.setattr(live, "LIVE_RECONNECT_MAX_WAIT_SECONDS", 0)
    monkeypatch.setattr(live, "LIVE_STATUS_INTERVAL_SECONDS", 0)
    first, second = FakeSocket(["before"], die_after=1), FakeSocket(["after"])
    answers = [first, OSError("down"), OSError("down"), OSError("down"), second]
    seen = []

    def connect(url, headers):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def meeting():
        yield from [quiet(0.5), tone(1.5), quiet(1.0)]
        _until_closed(first)
        yield quiet(0.2)  # the loss is noticed here; the first try fails
        # Two more fail while these are spoken (nobody hears them); the fourth,
        # after the last of them, opens the new session.
        for _ in range(3):
            yield tone(1.0)
            seen.append(live.read_status())
        yield from [quiet(0.5), tone(1.5), quiet(1.0)]

    ask = request(tmp_path)
    result = live.run(ask, chunks=meeting(), connect=connect)

    text = ask.transcript.read_text("utf-8")
    assert result.state == live.STATE_DONE
    # One line for the whole outage, and the time went on through it.
    assert text.count("⚠️") == 1
    assert text.startswith("(0:00) before\n\n⚠️ (0:03) The connection")
    assert text.endswith("(0:06) after\n")
    assert result.paragraphs == 2
    # What was said into the outage was not sent, and is not counted as sent:
    # only the two turns, each with its pre-roll and the pause that ended it.
    turn = config.LIVE_PREROLL_MS + 1500 + config.LIVE_PAUSE_MS
    assert result.seconds_sent == 2 * turn / 1000
    assert [status["connected"] for status in seen] == [False, False, True]


def test_a_session_that_opens_and_dies_at_once_is_one_outage(tmp_path, monkeypatch):
    """Each such cycle wrote its own ⚠️ line, on every piece of sound, without end."""
    monkeypatch.setattr(live, "LIVE_RECONNECT_WAIT_SECONDS", 0)
    monkeypatch.setattr(live, "LIVE_RECONNECT_MAX_WAIT_SECONDS", 0)
    first = FakeSocket(["before"], die_after=1)
    opened = [first]

    class Stillborn(FakeSocket):
        def send(self, message: str) -> None:
            super().send(message)
            self._inbox.put(None)  # accepted, then closed at once

    def connect(url, headers):
        if first.sent:
            opened.append(Stillborn())
        return opened[-1]

    def meeting():
        yield from [quiet(0.5), tone(1.5), quiet(1.0)]
        _until_closed(first)
        for _ in range(8):
            yield quiet(0.2)
            _until_closed(opened[-1])

    ask = request(tmp_path)
    result = live.run(ask, chunks=meeting(), connect=connect)

    assert len(opened) > 3
    assert ask.transcript.read_text("utf-8").count("⚠️") == 1
    assert result.paragraphs == 1


def test_a_connection_that_stays_lost_ends_the_session_with_what_it_has(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(live, "LIVE_RECONNECT_WAIT_SECONDS", 0)
    monkeypatch.setattr(live, "LIVE_RECONNECT_MAX_WAIT_SECONDS", 0)
    monkeypatch.setattr(live, "LIVE_RECONNECT_GIVE_UP_MINUTES", 0.1 / 60)
    first = FakeSocket(["before"], die_after=1)
    sockets = [first]

    def connect(url, headers):
        if sockets:
            return sockets.pop()
        raise OSError("down")

    def meeting():
        yield from [quiet(0.5), tone(1.5), quiet(1.0)]
        _until_closed(first)
        for _ in range(100):
            yield quiet(0.2)
            threading.Event().wait(0.01)

    ask = request(tmp_path)
    result = live.run(ask, chunks=meeting(), connect=connect)

    assert result.state == live.STATE_FAILED
    assert "could not be opened again" in result.message
    assert "Cannot reach OpenAI" in result.message
    assert ask.transcript.read_text("utf-8").startswith("(0:00) before\n\n⚠️")
    assert live.read_status()["state"] == live.STATE_FAILED
    assert not live.is_running()


def test_the_session_is_renewed_before_the_cap_without_a_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE_SESSION_MINUTES", 0)
    opened = []

    def connect(url, headers):
        opened.append(FakeSocket())
        return opened[-1]

    ask = request(tmp_path)
    result = live.run(ask, chunks=iter(TWO_TURNS), connect=connect)

    # Every quiet moment renewed it here; no turn was cut and nothing was marked.
    assert len(opened) >= 2
    assert all(socket.closed for socket in opened)
    assert result.paragraphs == 2
    assert "⚠️" not in ask.transcript.read_text("utf-8")


def test_a_renewal_that_fails_keeps_the_session_it_has(tmp_path, monkeypatch):
    """The old one was closed first: one failed connection ended the transcript."""
    monkeypatch.setattr(live, "LIVE_SESSION_MINUTES", 0)
    monkeypatch.setattr(live, "LIVE_RENEW_RETRY_SECONDS", 0)
    only = FakeSocket(["this is one", "this is two"])
    tries = []

    def connect(url, headers):
        tries.append(url)
        if len(tries) > 1:
            raise OSError("down")
        return only

    ask = request(tmp_path)
    result = live.run(ask, chunks=iter(TWO_TURNS), connect=connect)

    assert len(tries) >= 2
    assert result.state == live.STATE_DONE
    assert (
        ask.transcript.read_text("utf-8")
        == "(0:00) this is one\n\n(0:03) this is two\n"
    )


def test_credit_running_out_in_the_middle_ends_the_session(tmp_path):
    class Broke(FakeSocket):
        def send(self, message: str) -> None:
            super().send(message)
            if json.loads(message)["type"] == "input_audio_buffer.commit":
                self._inbox.put(
                    {"type": "error", "error": {"code": "insufficient_quota"}}
                )

    ask = request(tmp_path)
    result = live.run(
        ask, chunks=iter(TWO_TURNS), connect=connector(Broke(["this is one"]))
    )

    assert result.state == live.STATE_FAILED
    assert "credit" in result.message
    assert ask.transcript.read_text("utf-8").startswith("(0:00) this is one\n\n")


def test_the_transcript_is_named_by_the_moment_it_starts():
    from datetime import datetime

    path = live.default_transcript_path(datetime(2026, 12, 4, 23, 30, 5))

    assert path == config.get_settings().live_dir / "live 2026-12-04 23-30-05.txt"
    assert live.cost_of(3600) == pytest.approx(1.02)


def test_a_session_in_which_nothing_was_said_leaves_no_file(tmp_path):
    ask = request(tmp_path)

    result = live.run(ask, chunks=iter([quiet(3)]), connect=connector(FakeSocket()))

    assert (result.state, result.paragraphs, result.transcript) == ("done", 0, "")
    assert not ask.transcript.exists()
    assert live.read_status()["transcript"] == ""


# --- what another process sees of a session ------------------------------------


def test_the_status_is_the_new_sessions_own_from_the_first_instant(tmp_path):
    """Until its first sound, `live --status` and the page showed the session before."""
    live.run(
        request(tmp_path, transcript=tmp_path / "earlier.txt"),
        chunks=iter(TWO_TURNS),
        connect=connector(FakeSocket()),
    )
    ask = request(tmp_path)
    seen = {}

    def connect(url, headers):
        seen.update(live.read_status())
        return FakeSocket()

    live.run(ask, chunks=iter([]), connect=connect)

    assert seen["state"] == live.STATE_STARTING
    assert seen["transcript"] == str(ask.transcript)
    assert (seen["paragraphs"], seen["connected"]) == (0, False)


def test_a_start_that_fails_says_why_in_the_status(tmp_path):
    def connect(url, headers):
        raise OSError("getaddrinfo failed")

    with pytest.raises(LiveError):
        live.run(request(tmp_path), chunks=iter(TWO_TURNS), connect=connect)

    status = live.read_status()
    assert status["state"] == live.STATE_FAILED
    assert "Cannot reach OpenAI" in status["message"]
    assert status["transcript"] == ""


def test_an_unexpected_error_still_ends_the_session_properly(tmp_path):
    """The status stayed "running" for ever, and the text so far had no result."""

    def meeting():
        yield from TWO_TURNS[:3]
        raise RuntimeError("the sound device went away")

    ask = request(tmp_path)
    result = live.run(ask, chunks=meeting(), connect=connector(FakeSocket(["kept"])))

    assert result.state == live.STATE_FAILED
    assert "RuntimeError: the sound device went away" in result.message
    assert ask.transcript.read_text("utf-8") == "(0:00) kept\n"
    assert live.read_status()["state"] == live.STATE_FAILED
    assert not live.is_running()


def test_a_session_survives_a_listener_that_fails(tmp_path):
    def listener(line: str) -> None:
        raise OSError("standard error is closed")

    ask = request(tmp_path)
    result = live.run(
        ask,
        chunks=iter(TWO_TURNS),
        connect=connector(FakeSocket(["this is one", "this is two"])),
        on_paragraph=listener,
    )

    assert (result.state, result.paragraphs) == (live.STATE_DONE, 2)
    assert (
        ask.transcript.read_text("utf-8")
        == "(0:00) this is one\n\n(0:03) this is two\n"
    )


def test_stop_does_not_lose_finished_text_behind_a_turn_that_got_none(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(live, "LIVE_FINISH_WAIT_SECONDS", 0.3)

    class Forgetful(FakeSocket):
        """Acknowledges its first commit and never sends that turn's text."""

        forgot = False

        def send(self, message: str) -> None:
            event = json.loads(message)
            if event["type"] == "input_audio_buffer.commit" and not self.forgot:
                self.forgot = True
                self.sent.append(event)
                self._inbox.put(
                    {"type": "input_audio_buffer.committed", "item_id": "silent"}
                )
                return
            super().send(message)

    ask = request(tmp_path)
    result = live.run(
        ask, chunks=iter(TWO_TURNS), connect=connector(Forgetful(["second"]))
    )

    assert (result.state, result.paragraphs) == (live.STATE_DONE, 1)
    assert ask.transcript.read_text("utf-8") == (
        "⚠️ (0:00) No text came back for the speech at this moment.\n\n(0:03) second\n"
    )


def test_an_event_that_cannot_be_handled_does_not_end_the_reading(
    tmp_path, monkeypatch
):
    """One exception ended the only thread that reads the session's answers."""
    monkeypatch.setattr(live, "LIVE_FINISH_WAIT_SECONDS", 0.5)
    handle = live.LiveTranscript.handle

    def touchy(self, event: dict) -> None:
        if event["type"].endswith(".delta"):
            raise RuntimeError("an event nobody expected")
        handle(self, event)

    monkeypatch.setattr(live.LiveTranscript, "handle", touchy)
    ask = request(tmp_path)

    result = live.run(
        ask,
        chunks=iter(TWO_TURNS),
        connect=connector(FakeSocket(["this is one", "this is two"])),
    )

    assert result.paragraphs == 2


def test_a_start_waits_out_a_look_at_the_lock(tmp_path):
    """`is_running` holds the lock for an instant; a start just then was refused."""
    looking = live._only_session()
    looking.__enter__()
    threading.Timer(0.15, looking.__exit__, (None, None, None)).start()

    result = live.run(
        request(tmp_path), chunks=iter([]), connect=connector(FakeSocket())
    )

    assert result.state == live.STATE_DONE


def test_a_status_read_while_it_is_being_written_is_tried_again(monkeypatch):
    monkeypatch.setattr(live, "LIVE_STATE_RETRY_SECONDS", 0)
    path = config.get_settings().live_state_dir / config.LIVE_STATUS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"state": "runn', encoding="utf-8")
    reads = []
    real = type(path).read_text

    def read_text(self, *args, **kwargs):
        reads.append(self.name)
        if len(reads) == 3:
            path.write_text('{"state": "running"}', encoding="utf-8")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(path), "read_text", read_text)

    assert live.read_status() == {"state": "running"}
    assert len(reads) == 3


def test_the_key_is_not_in_a_requests_repr(tmp_path):
    assert "test-key" not in repr(request(tmp_path))


class _Child:
    """A started process that has already ended, or never does."""

    def __init__(self, ended: bool) -> None:
        self.ended = ended
        self.killed = False

    def poll(self) -> int | None:
        return 1 if self.ended else None

    def kill(self) -> None:
        self.killed = True


def test_the_page_starts_a_session_saying_exactly_what_it_means(monkeypatch):
    """An emptied field fell back to .env; a term starting with "-" was an option."""
    started = {}

    def popen(command, **options):
        started.update(command=command, env=options["env"])
        options["stdout"].write(b'{"message": "No output device."}')
        return _Child(ended=True)

    monkeypatch.setattr(live.subprocess, "Popen", popen)

    said = live.start_process(
        "typed-key", ("sr", "en"), ("-x", "Smart Scan"), False, "medium"
    )
    command = started["command"]
    assert said == "No output device."
    assert command[2:] == [
        "live",
        "--quiet",
        "--language=sr",
        "--language=en",
        "--keyword=-x",
        "--keyword=Smart Scan",
        "--no-microphone",
        "--delay=medium",
        "--who",
    ]
    # The settings have a key (the tests' own): none is handed over.
    assert "LIVE_API_KEY" not in started["env"]

    live.start_process("typed-key")
    assert started["command"][2:] == [
        "live",
        "--quiet",
        "--any-language",
        "--no-keywords",
        "--who",
    ]

    # Switched off in Settings: said too, or the session would ask `.env`.
    live.start_process("typed-key", who=False)
    assert started["command"][-1] == "--no-who"

    live.start_process("typed-key", paragraph_pause=2.5)
    assert started["command"][-1] == "--paragraph-pause=2.5"


def test_a_key_typed_into_the_page_is_handed_over_under_its_own_name(monkeypatch):
    """As OPENAI_API_KEY it was blanked by an empty line of the session's own .env."""
    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()
    started = {}

    def popen(command, **options):
        started.update(command=command, env=options["env"])
        return _Child(ended=True)

    monkeypatch.setattr(live.subprocess, "Popen", popen)

    live.start_process("typed-key")

    assert started["env"]["LIVE_API_KEY"] == "typed-key"
    assert "typed-key" not in " ".join(started["command"])


def test_a_child_that_never_takes_the_lock_is_not_left_behind(monkeypatch):
    child = _Child(ended=False)
    monkeypatch.setattr(live.subprocess, "Popen", lambda command, **options: child)
    monkeypatch.setattr(live, "LIVE_START_WAIT_SECONDS", 0.3)

    said = live.start_process("typed-key")

    assert said == "The live transcript did not start in time."
    assert child.killed


# --- a session that ends by itself when the meeting is over -------------------


def steadily(pieces, socket: FakeSocket):
    """Hand out sound no faster than the session's answers are taken.

    A test's sound comes as fast as the loop can take it, minutes of it in
    the instant an answer needs to cross from the reader thread: here each
    piece waits until the socket has nothing left to deliver.
    """
    for piece in pieces:
        yield piece
        for _ in range(500):
            if socket._inbox.empty():
                break
            threading.Event().wait(0.002)


def test_a_session_ends_by_itself_once_nothing_is_said_for_the_minutes_given(
    tmp_path,
):
    fed = []

    def meeting():
        for piece in [*TWO_TURNS, *[quiet(0.2)] * 2000]:
            fed.append(piece)
            yield piece

    socket = FakeSocket(["Dobro veče svima.", "That is all, goodbye."])
    ask = request(tmp_path, quiet_stop_minutes=0.1)

    result = live.run(
        ask, chunks=steadily(meeting(), socket), connect=connector(socket)
    )

    assert result.state == live.STATE_STOPPED
    assert result.message == "Stopped by itself: nothing was said for 0.1 minutes."
    assert result.paragraphs == 2
    assert ask.transcript.read_text("utf-8").endswith("That is all, goodbye.\n")
    # Six seconds after the last word (it ended 4.5 s in), not at the end of
    # the sound and not before.
    heard = sum(map(len, fed)) / 2 / RATE
    assert 4.5 + 6 <= heard < 4.5 + 6 + 2
    status = live.read_status()
    assert (status["state"], status["message"]) == (live.STATE_STOPPED, result.message)
    assert status["quiet_stop_minutes"] == 0.1


def test_a_session_that_never_hears_a_word_says_what_may_be_wrong(tmp_path):
    ask = request(tmp_path, quiet_stop_minutes=0.05)

    result = live.run(
        ask, chunks=iter([quiet(0.2)] * 2000), connect=connector(FakeSocket())
    )

    assert result.state == live.STATE_STOPPED
    assert "nothing was heard in 0.05 minutes" in result.message
    assert "wrong device" in result.message and "live --check" in result.message
    assert (result.transcript, result.seconds_sent) == ("", 0)


def test_a_session_told_never_to_end_by_itself_listens_on(tmp_path):
    # The request's own default: a caller that says nothing gets no such end.
    result = live.run(
        request(tmp_path),
        chunks=iter([quiet(0.2)] * 500),
        connect=connector(FakeSocket()),
    )

    assert (result.state, result.message) == (live.STATE_DONE, "")


def test_a_recording_is_not_ended_by_its_own_silence(tmp_path):
    ask = request(tmp_path, source=config.LIVE_SOURCE_FILE, quiet_stop_minutes=0.05)

    result = live.run(
        ask, chunks=iter([quiet(0.2)] * 500), connect=connector(FakeSocket())
    )

    assert result.state == live.STATE_DONE
    assert live.read_status()["quiet_stop_minutes"] == 0


def test_a_noise_that_gets_no_words_does_not_keep_a_session_alive(tmp_path):
    """Counted from the last loud sound, a door or a keyboard would hold it for ever."""
    noises = [tone(0.6), quiet(2.4)] * 40

    def meeting(socket):
        return steadily([quiet(0.5), tone(1.5), quiet(1.0), *noises], socket)

    # Each noise is long enough to be sent, and OpenAI finds no word in it.
    socket = FakeSocket(["Goodbye then."] + [""] * 40)
    ask = request(tmp_path, quiet_stop_minutes=0.1)

    result = live.run(ask, chunks=meeting(socket), connect=connector(socket))

    assert result.state == live.STATE_STOPPED
    assert "nothing was said for 0.1 minutes" in result.message
    assert result.paragraphs == 1
    assert len(socket.of("input_audio_buffer.commit")) < 8

    # The same sounds with words in them are a meeting that goes on.
    socket = FakeSocket()
    again = request(tmp_path, quiet_stop_minutes=0.1, transcript=tmp_path / "on.txt")

    result = live.run(again, chunks=meeting(socket), connect=connector(socket))

    assert result.state == live.STATE_DONE
    assert result.paragraphs == 41


def test_speech_whose_text_never_came_is_still_speech(tmp_path):
    page = live.LiveTranscript(tmp_path / "live.txt")
    failed = "conversation.item.input_audio_transcription.failed"

    def turn(item: str, began: float, ended: float) -> None:
        page.turn_started(began)
        page.turn_ended(ended)
        page.handle(_committed(item))

    turn("a", 1.0, 3.0)
    page.handle(_completed("a", "  "))
    assert page.spoke_until == 0.0  # no word in it: a noise

    turn("b", 5.0, 7.0)
    assert page.spoke_until == 0.0  # not known yet
    page.handle(_completed("b", "Yes."))
    assert page.spoke_until == 7.0

    turn("c", 9.0, 11.0)
    page.handle({"type": failed, "item_id": "c"})
    assert page.spoke_until == 11.0

    turn("d", 13.0, 15.0)
    page.connection_lost(16.0)
    assert page.spoke_until == 15.0

    turn("e", 20.0, 22.0)
    page.settle()
    assert page.spoke_until == 22.0


def test_the_minutes_a_connection_was_away_are_not_quiet(tmp_path):
    ask = request(tmp_path, quiet_stop_minutes=1)
    runner = live._Runner(ask, threading.Event(), connector(FakeSocket()), None)
    assert runner.quiet_seconds() == 0  # no session yet

    runner.open()
    runner.take(quiet(30))
    assert (runner.quiet_seconds(), runner.quiet_too_long()) == (30, "")

    # The connection goes: nobody listens, so nothing is known to be quiet.
    runner.close()
    runner.take(quiet(100))
    assert (runner.quiet_seconds(), runner.quiet_too_long()) == (0, "")

    # Back again: counted from here, not from before the outage.
    runner.session = live._Session(FakeSocket(), runner.on_event)
    runner.take(quiet(10))
    assert (runner.quiet_seconds(), runner.quiet_too_long()) == (10, "")
    runner.take(quiet(50))
    assert "nothing was heard in 1 minutes" in runner.quiet_too_long()

    # While somebody speaks it is not quiet, however long the silence before.
    runner.take(tone(1.0))
    assert runner.detector.in_turn
    assert (runner.quiet_seconds(), runner.quiet_too_long()) == (0, "")
    assert runner.status(live.STATE_RUNNING)["quiet_seconds"] == 0
    runner.close()


def test_the_status_says_how_long_it_has_been_quiet_and_whose_session_it_is(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(live, "LIVE_STATUS_INTERVAL_SECONDS", 0)
    seen = []

    def room():
        for count in range(60):
            if count in (10, 50):
                seen.append(live.read_status())
            yield quiet(0.2)

    live.run(
        request(tmp_path, quiet_stop_minutes=5),
        chunks=room(),
        connect=connector(FakeSocket()),
    )

    early, late = seen
    assert (early["quiet_seconds"], late["quiet_seconds"]) == (2, 10)
    assert early["quiet_stop_minutes"] == 5
    assert early["pid"] == os.getpid()


# --- a session started apart, and its answer ---------------------------------


def test_a_session_is_started_apart_with_the_options_it_was_given(monkeypatch):
    started = {}

    def popen(command, **options):
        started.update(command=command, env=options["env"])
        options["stdout"].write(b'{"message": "No OpenAI API key."}')
        return _Child(ended=True)

    monkeypatch.setattr(live.subprocess, "Popen", popen)

    said = live.start_detached(["--quiet", "--out=C:/meeting.txt", "--no-history"])

    assert said == "No OpenAI API key."
    assert started["command"][1:] == [
        str(config.BASE_DIR / "cli.py"),
        "live",
        "--quiet",
        "--out=C:/meeting.txt",
        "--no-history",
    ]
    assert "LIVE_API_KEY" not in started["env"]


def test_the_page_says_when_a_session_ends_and_whether_it_shows_its_window(
    monkeypatch,
):
    started = {}

    def popen(command, **options):
        started.update(command=command)
        return _Child(ended=True)

    monkeypatch.setattr(live.subprocess, "Popen", popen)

    live.start_process("typed-key", ("sr",), (), True, "low", True, 12.5, False)
    assert started["command"][-2:] == ["--stop-after-quiet=12.5", "--no-window"]

    live.start_process("typed-key", quiet_stop_minutes=0, window=True)
    assert started["command"][-2:] == ["--stop-after-quiet=0", "--window"]


def _state(name: str):
    folder = config.get_settings().live_state_dir
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def test_the_answer_of_a_session_started_apart_is_read_only_if_it_is_the_latest(
    monkeypatch,
):
    monkeypatch.setattr(live, "LIVE_WAIT_POLL_SECONDS", 0.01)
    answer = _state(config.LIVE_PROCESS_OUT_FILENAME)
    # Never started apart: no file at all.
    assert live.read_answer(wait=5) is None

    live._write_status({"state": "stopped", "started_at": "2026-12-05 22:00:00"})
    said = {"status": "stopped", "started_at": "2026-12-05 22:00:00", "row_id": 7}
    answer.write_text(json.dumps(said), encoding="utf-8")
    assert live.read_answer() == said

    # A later session ran in a terminal: the file still holds the older one's.
    live._write_status({"state": "stopped", "started_at": "2026-12-05 23:00:00"})
    assert live.read_answer(wait=5) is None

    # Started apart and ended from outside: the file was emptied and stays so.
    answer.write_text("", encoding="utf-8")
    assert live.read_answer() is None
    assert live.read_answer(wait=0.05) is None


def test_an_answer_still_being_written_is_waited_for(monkeypatch):
    monkeypatch.setattr(live, "LIVE_WAIT_POLL_SECONDS", 0.01)
    answer = _state(config.LIVE_PROCESS_OUT_FILENAME)
    answer.write_text('{"status": "stop', encoding="utf-8")
    live._write_status({"state": "stopped", "started_at": "2026-12-05 22:00:00"})
    said = {"status": "stopped", "started_at": "2026-12-05 22:00:00"}
    writer = threading.Timer(
        0.1, lambda: answer.write_text(json.dumps(said), encoding="utf-8")
    )
    writer.start()

    assert live.read_answer(wait=5) == said
    writer.join()


def test_waiting_for_the_end_returns_at_once_when_nothing_runs():
    live.wait_until_over()
    assert not live.is_running()


def test_a_process_counts_as_alive_until_it_has_ended():
    assert live.process_alive(os.getpid())

    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()

    assert not live.process_alive(ended.pid)
    assert not live.process_alive(0)
    assert not live.process_alive(-1)


def test_an_answer_is_waited_for_only_while_its_session_s_process_is_there(
    monkeypatch,
):
    """The title is asked for before the answer: long to wait, but not for nobody."""
    monkeypatch.setattr(live, "LIVE_WAIT_POLL_SECONDS", 0.01)
    answer = _state(config.LIVE_PROCESS_OUT_FILENAME)
    answer.write_text("", encoding="utf-8")
    started = "2026-12-06 09:00:00"
    live._write_status({"state": "stopped", "started_at": started, "pid": 4242})
    looked = []
    monkeypatch.setattr(live, "process_alive", lambda pid: looked.append(pid) or False)

    # Ended from outside: no answer can come, so it is not waited for.
    began = time.monotonic()
    assert live.read_answer(wait=60) is None
    assert time.monotonic() - began < 10
    assert looked == [4242]

    # What it wrote before it went is read all the same.
    said = {"status": "stopped", "started_at": started, "title": "Budget review"}
    answer.write_text(json.dumps(said), encoding="utf-8")
    assert live.read_answer(wait=60) == said

    # While it is there, the answer is waited for.
    answer.write_text("", encoding="utf-8")
    monkeypatch.setattr(live, "process_alive", lambda pid: True)
    writer = threading.Timer(
        0.1, lambda: answer.write_text(json.dumps(said), encoding="utf-8")
    )
    writer.start()
    assert live.read_answer(wait=60) == said
    writer.join()


# --- the pause that ends a paragraph, pausing a session, marking a moment ------


def test_a_session_keeps_a_sentence_with_a_pause_in_it_in_one_paragraph(tmp_path):
    socket = FakeSocket(["All of it, with the pause to think."])
    chunks = [quiet(0.5), tone(1.5), quiet(1.5), tone(1.5), quiet(2.0)]
    ask = request(tmp_path, paragraph_pause=2.0)

    result = live.run(ask, chunks=iter(chunks), connect=connector(socket))

    assert ask.transcript.read_text("utf-8") == (
        "(0:00) All of it, with the pause to think.\n"
    )
    assert result.paragraphs == 1
    assert len(socket.of("input_audio_buffer.commit")) == 1
    assert live.read_status()["paragraph_pause"] == 2.0


def test_a_session_keeps_speech_that_never_stops_in_one_paragraph(tmp_path):
    """The first whole meeting, 2026-12-07: a paragraph every 15 s, three in four
    ending inside a sentence, because nobody stops for a second in a meeting."""
    socket = FakeSocket(
        ["some suppliers may have", "Inventory on both sides.", "A new thought."]
    )
    fluent = speech(config.LIVE_SOFT_TURN_SECONDS + 1)
    chunks = [fluent, quiet(0.3), tone(3.0), quiet(1.5), tone(2.0), quiet(1.5)]
    ask = request(tmp_path)

    result = live.run(
        ask, chunks=steadily(iter(chunks), socket), connect=connector(socket)
    )

    # Three turns were sent for their text; the first ended by its length, so
    # the second is in its paragraph, and the pause after that one ends it.
    assert len(socket.of("input_audio_buffer.commit")) == 3
    assert ask.transcript.read_text("utf-8") == (
        "(0:00) some suppliers may have Inventory on both sides.\n\n"
        "(0:20) A new thought.\n"
    )
    assert result.paragraphs == 2


def test_a_session_tells_its_text_which_pause_ends_a_paragraph(tmp_path):
    """A long turn, more than a second of quiet, and the speaker goes on: one
    paragraph where the pause is two seconds, set at the start or while it
    listens (with the pause of one second it would be two)."""
    fluent = speech(config.LIVE_SOFT_TURN_SECONDS + 1)
    talk = [fluent, quiet(1.2), tone(3.0), quiet(2.5)]
    texts = ["it goes on and on and", "On it goes after a breath."]
    whole = "(0:00) it goes on and on and On it goes after a breath.\n"

    socket = FakeSocket(list(texts))
    ask = request(tmp_path / "set", paragraph_pause=2.0)
    live.run(ask, chunks=steadily(iter(talk), socket), connect=connector(socket))
    assert ask.transcript.read_text("utf-8") == whole

    def meeting():
        yield quiet(0.3)
        assert live.request_paragraph_pause(2.0)
        yield quiet(0.2)
        yield from talk

    socket = FakeSocket(list(texts))
    ask = request(tmp_path / "changed")
    live.run(ask, chunks=steadily(meeting(), socket), connect=connector(socket))
    assert ask.transcript.read_text("utf-8") == whole

    # And with the pause of one second, the quiet ends the paragraph.
    socket = FakeSocket(list(texts))
    ask = request(tmp_path / "usual")
    live.run(ask, chunks=steadily(iter(talk), socket), connect=connector(socket))
    assert ask.transcript.read_text("utf-8") == (
        "(0:00) it goes on and on and\n\n(0:17) On it goes after a breath.\n"
    )


def test_a_paused_session_hears_nothing_until_it_goes_on(tmp_path):
    seen = {}
    socket = FakeSocket(["Before the break.", "After the break."])

    def meeting():
        yield from [quiet(0.5), tone(1.5), quiet(1.0)]
        seen["paused"] = live.request_pause()
        # Said during the pause: neither heard nor sent.
        yield from [tone(2.0), quiet(1.0)]
        seen["asked"] = live.pause_asked()
        seen["resumed"] = live.request_resume()
        yield from [tone(1.5), quiet(1.0)]

    ask = request(tmp_path)
    result = live.run(
        ask, chunks=steadily(meeting(), socket), connect=connector(socket)
    )

    assert seen == {"paused": True, "asked": True, "resumed": True}
    assert ask.transcript.read_text("utf-8") == (
        "(0:00) Before the break.\n\n"
        "⏸️ (0:03) Paused: what is said from here on is not transcribed.\n\n"
        "▶️ (0:06) Listening again.\n\n"
        "(0:06) After the break.\n"
    )
    assert len(socket.of("input_audio_buffer.commit")) == 2
    # A line about a pause is not a paragraph, and the pause was not paid for.
    assert result.paragraphs == 2
    first = config.LIVE_PREROLL_MS + 1500 + config.LIVE_PAUSE_MS
    second = 1500 + config.LIVE_PAUSE_MS
    assert result.seconds_sent == (first + second) / 1000
    assert live.read_status()["paused"] is False
    assert not live.pause_asked()


def test_what_was_being_said_when_the_pause_came_still_gets_its_text(tmp_path):
    """Its turn ends at the pause; it does not go on with what is said afterwards."""
    socket = FakeSocket(["Cut off by the pause.", "Said after it."])

    def meeting():
        yield from [quiet(0.5), tone(1.5)]
        live.request_pause()
        yield from [tone(0.2)] * 5
        live.request_resume()
        yield from [tone(1.0), quiet(1.0)]

    ask = request(tmp_path)
    live.run(ask, chunks=steadily(meeting(), socket), connect=connector(socket))

    assert ask.transcript.read_text("utf-8") == (
        "(0:00) Cut off by the pause.\n\n"
        "⏸️ (0:02) Paused: what is said from here on is not transcribed.\n\n"
        "▶️ (0:03) Listening again.\n\n"
        "(0:03) Said after it.\n"
    )
    assert len(socket.of("input_audio_buffer.commit")) == 2


def test_a_session_forgotten_while_paused_still_ends_by_itself(tmp_path):
    fed = []

    def meeting():
        yield from TWO_TURNS
        live.request_pause()
        # People go on talking; a paused session does not hear them.
        for piece in [tone(0.2)] * 2000:
            fed.append(piece)
            yield piece

    socket = FakeSocket()
    ask = request(tmp_path, quiet_stop_minutes=0.1)

    result = live.run(
        ask, chunks=steadily(meeting(), socket), connect=connector(socket)
    )

    assert result.state == live.STATE_STOPPED
    assert result.message == (
        "Stopped by itself: it was paused, and nothing had been said for 0.1 minutes."
    )
    assert len(socket.of("input_audio_buffer.commit")) == 2
    # Six seconds after the last word (it ended 4.5 s in, the pause began at 5.5).
    assert 5 <= len(fed) * 0.2 < 5 + 2
    # A session that is over is not paused, and the next one does not start so.
    assert live.read_status()["paused"] is False
    assert not live.pause_asked()


def test_a_pause_left_behind_is_not_asked_of_the_next_session(tmp_path):
    state = config.get_settings().live_state_dir
    state.mkdir(parents=True, exist_ok=True)
    (state / config.LIVE_PAUSE_FILENAME).write_text("pause", encoding="utf-8")
    (state / config.LIVE_MARK_FILENAME).write_text("old\n", encoding="utf-8")
    ask = request(tmp_path)

    live.run(ask, chunks=iter(TWO_TURNS), connect=connector(FakeSocket()))

    assert (
        ask.transcript.read_text("utf-8") == "(0:00) the turn 1\n\n(0:03) the turn 2\n"
    )


def test_a_moment_can_be_marked_from_outside(tmp_path):
    seen = {}
    socket = FakeSocket(["The price is forty-two.", "Next point."])

    def meeting():
        yield from [quiet(0.5), tone(1.5), quiet(1.0)]
        seen["marked"] = live.request_mark("the  price\nagreed")
        seen["again"] = live.request_mark()
        yield from [quiet(0.2)] * 5
        yield from [tone(1.5), quiet(1.0)]

    ask = request(tmp_path)
    result = live.run(
        ask, chunks=steadily(meeting(), socket), connect=connector(socket)
    )

    assert seen == {"marked": True, "again": True}
    assert ask.transcript.read_text("utf-8") == (
        "(0:00) The price is forty-two.\n\n"
        "📌 (0:03) Marked: the price agreed\n\n"
        "📌 (0:03) Marked.\n\n"
        "(0:04) Next point.\n"
    )
    assert result.paragraphs == 2
    state = config.get_settings().live_state_dir
    assert not (state / config.LIVE_MARK_FILENAME).exists()
    assert not (state / config.LIVE_MARK_TAKEN_FILENAME).exists()


def test_a_mark_made_just_before_the_end_is_still_written(tmp_path):
    def meeting():
        yield from TWO_TURNS
        live.request_mark("last word")

    ask = request(tmp_path)
    live.run(ask, chunks=meeting(), connect=connector(FakeSocket()))

    assert ask.transcript.read_text("utf-8").endswith(
        "(0:03) the turn 2\n\n📌 (0:05) Marked: last word\n"
    )


def test_pausing_from_outside_waits_until_the_session_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE_STATUS_INTERVAL_SECONDS", 0.0)
    seen = {}

    def room():
        for count in range(10_000):
            if count == 5:
                threading.Thread(target=ask_from_outside).start()
            if "resumed" in seen:
                return
            yield quiet(0.2)
            time.sleep(0.005)

    def ask_from_outside():
        seen["paused"] = live.set_paused(True)
        seen["status"] = live.read_status()["paused"]
        seen["resumed"] = live.set_paused(False)

    live.run(request(tmp_path), chunks=room(), connect=connector(FakeSocket()))

    assert seen == {"paused": True, "status": True, "resumed": True}


def test_the_pause_that_ends_a_paragraph_can_be_changed_while_it_listens(tmp_path):
    seen = {}
    # Three words and more each: a word or two would join the paragraph before.
    socket = FakeSocket(
        ["The first one said.", "The second one said.", "The third, with a pause."]
    )

    def meeting():
        # A second and a half of quiet ends a paragraph while the pause is one.
        yield from [quiet(0.5), tone(1.5), quiet(1.5), tone(1.5), quiet(1.5)]
        seen["asked"] = live.request_paragraph_pause(2.0)
        yield quiet(0.2)
        seen["status"] = live.read_status()["paragraph_pause"]
        # And no longer once it is two.
        yield from [tone(1.5), quiet(1.5), tone(1.5), quiet(2.5)]

    ask = request(tmp_path)
    result = live.run(
        ask, chunks=steadily(meeting(), socket), connect=connector(socket)
    )

    assert seen == {"asked": True, "status": 2.0}
    assert ask.transcript.read_text("utf-8") == (
        "(0:00) The first one said.\n\n"
        "(0:03) The second one said.\n\n"
        "(0:06) The third, with a pause.\n"
    )
    assert len(socket.of("input_audio_buffer.commit")) == 3
    # What the session ended with, for whoever reads its result.
    assert result.paragraph_pause == 2.0
    assert live.read_status()["paragraph_pause"] == 2.0
    state = config.get_settings().live_state_dir
    assert not (state / config.LIVE_PARAGRAPH_FILENAME).exists()
    assert not (state / config.LIVE_PARAGRAPH_TAKEN_FILENAME).exists()


def test_a_pause_the_app_does_not_take_is_not_taken_by_a_session(tmp_path):
    seen = []

    def meeting():
        yield quiet(0.2)
        for asked in (60.0, 0.1):
            live.request_paragraph_pause(asked)
            yield quiet(0.2)
            seen.append(live.read_status()["paragraph_pause"])
        state = config.get_settings().live_state_dir
        (state / config.LIVE_PARAGRAPH_FILENAME).write_text("soon", encoding="utf-8")
        yield from [quiet(0.2)] * 6
        seen.append(live.read_status()["paragraph_pause"])

    live.run(request(tmp_path), chunks=meeting(), connect=connector(FakeSocket()))

    assert seen == [1.0, 1.0, 1.0]
    state = config.get_settings().live_state_dir
    assert not (state / config.LIVE_PARAGRAPH_FILENAME).exists()


def test_a_new_pause_left_behind_is_not_taken_by_the_next_session(tmp_path):
    state = config.get_settings().live_state_dir
    state.mkdir(parents=True, exist_ok=True)
    (state / config.LIVE_PARAGRAPH_FILENAME).write_text("5", encoding="utf-8")

    live.run(request(tmp_path), chunks=iter(TWO_TURNS), connect=connector(FakeSocket()))

    assert live.read_status()["paragraph_pause"] == 1.0
    assert not (state / config.LIVE_PARAGRAPH_FILENAME).exists()


def test_nothing_is_asked_of_a_session_that_does_not_run():
    assert live.request_paragraph_pause(2.0) is False
    assert live.set_paragraph_pause(2.0) is None
    state = config.get_settings().live_state_dir
    assert not (state / config.LIVE_PARAGRAPH_FILENAME).exists()


def test_changing_the_pause_from_outside_waits_until_the_session_says_so(tmp_path):
    seen = {}

    def room():
        for count in range(10_000):
            if count == 5:
                threading.Thread(target=ask_from_outside).start()
            if "status" in seen:
                return
            yield quiet(0.2)
            time.sleep(0.005)

    def ask_from_outside():
        changed = live.set_paragraph_pause(2.5)
        seen["changed"] = changed
        seen["status"] = live.read_status()["paragraph_pause"]

    result = live.run(request(tmp_path), chunks=room(), connect=connector(FakeSocket()))

    assert seen == {"changed": True, "status": 2.5}
    assert result.paragraph_pause == 2.5


# --- how loud each side is ---------------------------------------------------


def test_a_session_says_how_loud_each_side_was_since_its_last_status(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(live, "LIVE_STATUS_INTERVAL_SECONDS", 0.0)
    seen = []

    def meeting():
        yield heard(them=tone(1.0, loud(3000)), me=quiet(1.0))
        seen.append(live.read_status()["levels"])
        # Only what came since the status before: the speakers are quiet now.
        yield heard(them=quiet(1.0), me=tone(1.0, loud(3000)))
        seen.append(live.read_status()["levels"])
        # Sound of one device (no microphone): one level, the speakers'.
        yield quiet(1.0)
        seen.append(live.read_status()["levels"])

    live.run(request(tmp_path), chunks=meeting(), connect=connector(FakeSocket()))

    assert seen == [
        {"speakers": -20.8, "microphone": None},
        {"speakers": None, "microphone": -20.8},
        {"speakers": None},
    ]
    # A session that is over listens to nothing.
    assert live.read_status()["levels"] is None


def test_the_loudest_moment_between_two_statuses_is_what_is_said(tmp_path):
    """A word and then quiet within one second must still show."""
    seen = []

    def meeting():
        # The first status follows the first piece of sound; the next would
        # come a second later.
        yield quiet(0.2)
        seen.append(live.read_status()["levels"])
        yield from [tone(0.2, loud(3000)), quiet(0.2), tone(0.2, loud(500))]
        # A change that is asked for makes the session say its status at once.
        live.request_paragraph_pause(2.0)
        yield quiet(0.2)
        seen.append(live.read_status()["levels"])

    live.run(request(tmp_path), chunks=meeting(), connect=connector(FakeSocket()))

    # Not the last piece of sound, which was quiet, nor the one before it.
    assert seen == [{"speakers": None}, {"speakers": -20.8}]


def test_a_paused_session_and_a_recording_say_so_in_their_levels(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE_STATUS_INTERVAL_SECONDS", 0.0)
    seen = []

    def meeting():
        yield tone(0.2, loud(3000))
        seen.append(live.read_status()["levels"])
        live.request_pause()
        yield tone(0.2, loud(3000))
        seen.append(live.read_status()["levels"])
        live.request_resume()
        yield tone(0.2, loud(3000))
        seen.append(live.read_status()["levels"])

    ask = request(tmp_path, source=config.LIVE_SOURCE_FILE)
    live.run(ask, chunks=meeting(), connect=connector(FakeSocket()))

    # Nothing is heard while it is paused, and nothing is shown.
    assert seen == [{"recording": -20.8}, None, {"recording": -20.8}]


def test_a_piece_of_sound_is_as_loud_as_its_loudest_tenth_of_a_second():
    piece = tone(0.2, loud(500)) + tone(0.1, loud(3000)) + quiet(0.25)

    (peak,) = live._loudest(piece)
    assert 2990 <= peak <= 3000
    # Device by device, in the order they were opened.
    silent, spoken = live._loudest(heard(them=quiet(0.3), me=piece))
    assert (silent, spoken) == (0, peak)
    # No sound, and a piece that ends in the middle of a sample, are no fault.
    assert live._loudest(b"") == [0]
    assert live._loudest(tone(0.1, loud(3000)) + b"\x01\x02\x03")[0] >= 2990


def test_a_level_fills_its_bar_between_the_floor_and_full():
    floor, full = config.LIVE_LEVEL_FLOOR_DBFS, config.LIVE_LEVEL_FULL_DBFS
    assert live.level_share(None) == 0.0
    assert live.level_share(floor - 5) == 0.0
    assert live.level_share(full + 5) == 1.0
    assert live.level_share((floor + full) / 2) == 0.5
    # What counts as speech for a paragraph counts as speech on the bar.
    edge = live._dbfs(config.LIVE_SILENCE_RMS)
    assert live.level_loud(edge)
    assert not live.level_loud(edge - 0.1)
    assert not live.level_loud(None)
    assert 0.0 < live.level_share(edge) < 0.5


def test_the_last_sessions_status_follows_a_transcript_that_was_moved(tmp_path):
    ask = request(tmp_path)
    live.run(ask, chunks=iter(TWO_TURNS), connect=connector(FakeSocket()))
    kept = tmp_path / "kept" / "live 2026-12-04 23-30-00 - the budget.txt"

    assert not live.transcript_moved("another name.txt", kept)
    assert live.read_status()["transcript"] == str(ask.transcript)

    assert live.transcript_moved(ask.transcript.name, kept)
    status = live.read_status()
    assert status["transcript"] == str(kept)
    assert (status["state"], status["paragraphs"]) == (live.STATE_DONE, 2)


# --- the test of the sound -----------------------------------------------------


def test_a_check_says_what_each_device_gave(tmp_path):
    sound = [heard(them=tone(1.0, loud(3000)), me=quiet(1.0))] * 3

    said = live.check_sound(seconds=3, chunks=iter(sound))

    assert said["seconds"] == 3.0
    peak = said["speakers"].pop("peak_rms")
    assert 2990 <= peak <= 3000
    assert said["speakers"] == {
        "device": "",
        "heard": True,
        "loud_seconds": 3.0,
        "peak_dbfs": -20.8,
    }
    assert said["microphone"] == {
        "device": "",
        "heard": False,
        "loud_seconds": 0.0,
        "peak_rms": 0,
        "peak_dbfs": None,
    }
    assert said["silence_rms"] == config.LIVE_SILENCE_RMS
    assert said["message"].startswith("The speakers' sound arrives.")
    assert "say something while it checks" in said["message"]
    # Device by device, what was heard first, and how each is to be read.
    assert [(part["side"], part["level"]) for part in said["parts"]] == [
        ("speakers", live.CHECK_OK),
        ("microphone", live.CHECK_PROBLEM),
    ]
    assert " ".join(part["message"] for part in said["parts"]) == said["message"]
    # Nothing of it reaches a session, a file or a status.
    assert live.read_status() is None and not list(tmp_path.rglob("*.txt"))


def test_silent_speakers_are_not_called_a_fault():
    """A loopback device gives nothing at all while nothing plays."""
    sound = [heard(them=quiet(1.0), me=tone(1.0))] * 2

    said = live.check_sound(seconds=2, chunks=iter(sound))

    assert not said["speakers"]["heard"]
    # What was heard comes first, and the silent speakers are a note, not a
    # problem: the owner spoke, was heard, and read the answer as "the test
    # does not work" when it began with the speakers (2026-12-06).
    assert [(part["side"], part["level"]) for part in said["parts"]] == [
        ("microphone", live.CHECK_OK),
        ("speakers", live.CHECK_NOTE),
    ]
    assert said["message"].startswith("The microphone hears you. Nothing was playing")
    assert "let the call or a video play and test again" in said["message"]


def test_speakers_that_gave_only_something_quiet_are_told_apart_from_silent_ones():
    faint = [heard(them=tone(1.0, loud(50)), me=tone(1.0))]

    said = live.check_sound(seconds=1, chunks=iter(faint))

    speakers = said["parts"][1]
    assert (speakers["side"], speakers["level"]) == ("speakers", live.CHECK_NOTE)
    assert "too quiet to count as speech" in speakers["message"]


def test_a_click_is_not_taken_for_a_microphone_that_works():
    click = heard(them=quiet(1.0), me=tone(0.1) + quiet(0.9))

    said = live.check_sound(seconds=1, chunks=iter([click]))

    assert said["microphone"]["peak_rms"] > config.LIVE_SILENCE_RMS
    assert (said["microphone"]["heard"], said["microphone"]["loud_seconds"]) == (
        False,
        0.1,
    )


def test_a_check_without_a_microphone_says_which_kind_it_is():
    both = [heard(them=tone(1.0), me=tone(1.0))]
    alone = live.Sound(tone(1.0))
    alone.sides = (tone(1.0),)

    left_out = live.check_sound(seconds=1, microphone=False, chunks=iter(both))
    assert left_out["microphone"] is None
    assert left_out["message"] == "The speakers' sound arrives."

    none_found = live.check_sound(seconds=1, chunks=iter([alone]))
    assert none_found["microphone"] is None
    assert "No microphone was found" in none_found["message"]
    assert none_found["parts"][1]["level"] == live.CHECK_PROBLEM


def test_a_check_ends_after_its_seconds_and_lets_go_of_the_devices():
    closed = []

    def devices():
        try:
            while True:
                yield heard(them=tone(0.2), me=tone(0.2))
        finally:
            closed.append(True)

    said = live.check_sound(seconds=1, chunks=devices())

    assert (said["seconds"], closed) == (1.0, [True])


def test_the_devices_are_named_in_what_a_check_says(monkeypatch):
    def capture(stop, microphone, devices):
        devices += ["Headphones (WH-1000XM4)", "Microphone (Jabra)"]
        yield heard(them=tone(1.0), me=tone(1.0))

    monkeypatch.setattr(live, "capture", capture)

    said = live.check_sound(seconds=1)

    assert said["speakers"]["device"] == "Headphones (WH-1000XM4)"
    assert said["message"] == (
        "The speakers' sound arrives (Headphones (WH-1000XM4)). "
        "The microphone hears you (Microphone (Jabra))."
    )


def test_a_check_says_how_loud_each_side_is_while_it_listens():
    said = []
    sound = [
        heard(them=tone(1.0, loud(3000)), me=quiet(1.0)),
        heard(them=quiet(1.0), me=tone(1.0, loud(3000))),
    ]

    live.check_sound(seconds=2, chunks=iter(sound), on_progress=said.append)

    assert said == [
        {"left": 1.0, "levels": {"speakers": -20.8, "microphone": None}},
        {"left": 0.0, "levels": {"speakers": None, "microphone": -20.8}},
    ]


def test_a_check_of_the_speakers_alone_has_one_level():
    said = []

    live.check_sound(
        seconds=1, microphone=False, chunks=iter([tone(1.0)]), on_progress=said.append
    )

    assert [list(piece["levels"]) for piece in said] == [["speakers"]]


class FakeCheck:
    """Stands in for the process of a sound check the page started."""

    def __init__(self) -> None:
        self.code: int | None = None
        self.killed = False

    def poll(self) -> int | None:
        return self.code

    def kill(self) -> None:
        self.killed = True
        self.code = 1


@pytest.fixture
def check(monkeypatch) -> dict:
    """The sound checks ``start_check`` starts: their commands and the last process."""
    world = {"ran": [], "process": None}

    def popen(command, **options):
        world["ran"].append(command)
        world["process"] = FakeCheck()
        return world["process"]

    monkeypatch.setattr(live.subprocess, "Popen", popen)
    monkeypatch.setattr(live, "_check", {})
    return world


def test_the_page_starts_the_check_and_reads_how_it_stands(check):
    # The answer of the check before must not be taken for this one's.
    live.write_check({"status": "checked", "seconds": 5.0}, sure=True)

    assert live.start_check() is None
    assert live.read_check() is None
    assert live.check_answer() is None

    live.write_check({"left": 3.2, "levels": {"speakers": -30.0}})
    assert live.check_answer() is None
    assert live.read_check() == {"left": 3.2, "levels": {"speakers": -30.0}}

    live.write_check({"status": "checked", "seconds": 5.0}, sure=True)
    assert live.check_answer() == {"status": "checked", "seconds": 5.0}

    assert live.start_check(microphone=False) is None
    assert [command[2:] for command in check["ran"]] == [
        ["live", "--check"],
        ["live", "--check", "--no-microphone"],
    ]


def test_a_check_that_ends_without_an_answer_is_said_to_have_failed(check):
    live.start_check()
    check["process"].code = 1

    answer = live.check_answer()

    assert answer["status"] == live.STATE_FAILED
    assert "gave no answer" in answer["message"]


def test_an_answer_written_as_the_check_ends_is_still_taken(check, monkeypatch):
    """The command writes its answer and ends: a look between the two must not fail."""
    live.start_check()
    reads = []

    def read():
        reads.append(1)
        if len(reads) == 1:
            # Not there at the first look; the command has ended by the second.
            check["process"].code = 0
            return None
        return {"status": "checked", "seconds": 5.0}

    monkeypatch.setattr(live, "read_check", read)

    assert live.check_answer() == {"status": "checked", "seconds": 5.0}


def test_a_check_that_takes_too_long_is_ended(check, monkeypatch):
    live.start_check()
    assert live.check_answer() is None
    monkeypatch.setattr(live, "LIVE_CHECK_START_SECONDS", -config.LIVE_CHECK_SECONDS)

    answer = live.check_answer()

    assert check["process"].killed
    assert answer["status"] == live.STATE_FAILED


def test_a_check_that_cannot_be_started_says_so(check, monkeypatch):
    def popen(command, **options):
        raise OSError("no such file")

    monkeypatch.setattr(live.subprocess, "Popen", popen)

    assert "could not be started" in live.start_check()
