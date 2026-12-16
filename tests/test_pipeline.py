"""The OpenAI transcription pipeline end to end, with a fake client and fake audio.

No network and no ffmpeg: the recording is generated with pydub, chunk export
writes a small marker file instead of an MP3, and the client is a stand-in that
answers per chunk.
"""

import re
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from pydub import AudioSegment
from pydub.generators import Sine

import checkpoints
import config
import db
import openai_api
import runs
import transcribe
from exceptions import (
    IncompleteTranscriptionError,
    OpenAIAccountError,
    TranscriptionError,
)

MINUTE = 60_000


_SECOND = Sine(440, sample_rate=16000, bit_depth=16).to_audio_segment(duration=1000)


def _tone(ms: int) -> AudioSegment:
    # One generated second repeated: generating minutes sample by sample is slow.
    return (_SECOND * (ms // 1000 + 1))[:ms]


def _fake_export(segment, temp_folder: Path, name: str) -> Path:
    path = temp_folder / f"{name}.mp3"
    path.write_text(f"{name}|{len(segment)}", encoding="utf-8")
    return path


def _rate_limit_error(code: str) -> openai.RateLimitError:
    body = {"message": "no", "type": code, "code": code}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.openai.com/v1/x"), json=body
    )
    return openai.RateLimitError("Error code: 429", response=response, body=body)


def _server_error() -> openai.InternalServerError:
    response = httpx.Response(
        500, request=httpx.Request("POST", "https://api.openai.com/v1/x")
    )
    return openai.InternalServerError(
        "Error code: 500", response=response, body={"message": "boom"}
    )


class FakeClient:
    """Answers each chunk with ``answer(name, length_ms)`` and records the calls."""

    def __init__(self, answer):
        self.calls: list[tuple[str, int]] = []
        # What each call sent besides the model and the file (``extra_body``).
        self.extras: list[dict] = []
        self._answer = answer
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    def create(self, model, file, response_format=None, **extra):
        name, length = file.read().decode().split("|")
        self.calls.append((name, int(length)))
        self.extras.append(extra)
        return self._answer(name, int(length))

    def close(self):
        pass


def _text(text: str, tokens: int = 100, segments=None):
    return SimpleNamespace(
        text=text,
        usage={"input_tokens": 1_000, "output_tokens": tokens},
        segments=segments or [],
    )


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """Run transcribe_openai on generated audio; returns a runner and the paths."""
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"stands in for the audio file (hashed for checkpoints)")
    output = tmp_path / "out.txt"
    monkeypatch.setattr(transcribe, "_export_chunk", _fake_export)

    spent = []

    def run(audio: AudioSegment, client: FakeClient, **kwargs):
        monkeypatch.setattr(transcribe, "_load_audio", lambda path, folder: audio)
        monkeypatch.setattr(openai_api, "make_client", lambda key: client)
        spent.append(transcribe.transcribe_openai(source, output, "test-key", **kwargs))
        return output.read_text(encoding="utf-8")

    return SimpleNamespace(run=run, source=source, output=output, spent=spent)


def _saved_chunks(source: Path, model: str = config.DEFAULT_MODEL) -> int:
    return transcribe.saved_chunk_count(checkpoints.file_digest(source), model)


def test_chunk_length_depends_on_the_model():
    assert transcribe.segment_minutes("gpt-4o-transcribe") == 5
    assert transcribe.segment_minutes("whisper-1") == 10
    assert transcribe.segment_minutes("some-future-model") == 5


def test_chunk_length_can_be_set_for_every_model(monkeypatch):
    monkeypatch.setenv("SEGMENT_DURATION_MINUTES", "3")
    config.get_settings.cache_clear()
    assert transcribe.segment_minutes("whisper-1") == 3


def test_cuts_move_to_a_nearby_pause():
    # Speech with a pause from 4:52 to 4:54, i.e. 7 s before the 5:00 mark.
    audio = _tone(292_000) + AudioSegment.silent(2_000, 16000) + _tone(200_000)
    bounds = transcribe._chunk_bounds(audio, 5 * MINUTE)

    first_cut = bounds[0][1]
    assert 292_000 <= first_cut <= 294_000
    assert bounds[-1][1] == len(audio)
    assert all(a[1] == b[0] for a, b in pairwise(bounds))


def test_a_tiny_tail_joins_the_previous_chunk():
    # 10:05 in 5-minute chunks: the 5 s tail must not become its own request.
    bounds = transcribe._chunk_bounds(_tone(10 * MINUTE + 5_000), 5 * MINUTE)
    assert len(bounds) == 2
    assert bounds[-1][1] == 10 * MINUTE + 5_000


def test_gpt4o_audio_goes_out_in_five_minute_chunks(pipeline):
    client = FakeClient(lambda name, ms: _text(f"Part {name}."))
    text = pipeline.run(_tone(12 * MINUTE), client)

    assert [name for name, _ in client.calls] == ["chunk_000", "chunk_001", "chunk_002"]
    assert all(ms <= 5 * MINUTE + 10_000 for _, ms in client.calls)
    assert "Part chunk_000." in text and "Part chunk_002." in text


def test_an_answer_cut_off_by_the_output_cap_is_split_and_redone(pipeline):
    def answer(name, ms):
        # Anything longer than 3 minutes "fills" the 2,000-token cap.
        if ms > 3 * MINUTE:
            return _text(f"Truncated {name}", tokens=2048)
        return _text(f"Complete {name}.", tokens=900)

    client = FakeClient(answer)
    text = pipeline.run(_tone(5 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_000a",
        "chunk_000b",
    ]
    assert "Truncated" not in text
    assert "Complete chunk_000a." in text and "Complete chunk_000b." in text


def test_a_failed_chunk_keeps_the_paid_parts_and_a_rerun_resumes(pipeline):
    audio = _tone(12 * MINUTE)

    def failing(name, ms):
        if name == "chunk_002":
            raise _server_error()
        return _text(f"Said in {name}.")

    first = FakeClient(failing)
    with pytest.raises(IncompleteTranscriptionError) as stopped:
        pipeline.run(audio, first)

    assert (stopped.value.completed, stopped.value.total) == (2, 3)
    partial = pipeline.output.read_text(encoding="utf-8")
    assert "Said in chunk_000." in partial and "Said in chunk_001." in partial
    assert "⚠️" in partial and "Not transcribed" in partial
    assert _saved_chunks(pipeline.source) == 2

    second = FakeClient(lambda name, ms: _text(f"Said in {name}."))
    text = pipeline.run(audio, second)

    # Only the missing chunk is sent (and paid for) again.
    assert [name for name, _ in second.calls] == ["chunk_002"]
    assert "Said in chunk_000." in text and "Said in chunk_002." in text
    assert "⚠️" not in text

    # The checkpoints outlive a successful run until the caller has stored the
    # result: a run stopped right after its last chunk can still finish free.
    assert _saved_chunks(pipeline.source) == 3
    third = FakeClient(lambda name, ms: _text("never sent"))
    assert pipeline.run(audio, third) == text
    assert third.calls == []


def test_no_credit_stops_at_the_first_request(pipeline):
    def refused(name, ms):
        raise _rate_limit_error("insufficient_quota")

    client = FakeClient(refused)
    with pytest.raises(OpenAIAccountError, match="credit exhausted"):
        pipeline.run(_tone(12 * MINUTE), client)

    assert len(client.calls) == 1
    assert _saved_chunks(pipeline.source) == 0


def test_whisper_segments_are_placed_on_the_recording_timeline(pipeline):
    def answer(name, ms):
        segment = SimpleNamespace(start=1.0, end=2.0, text=f" Hello from {name}. ")
        return _text("unused", segments=[segment])

    client = FakeClient(answer)
    text = pipeline.run(_tone(12 * MINUTE), client, model="whisper-1")

    # whisper-1 uses 10-minute chunks, so the second starts at about 10:00.
    assert "(0:01) Hello from chunk_000." in text
    assert "(10:0" in text and "Hello from chunk_001." in text


def test_serbian_cyrillic_comes_out_in_latin(pipeline):
    client = FakeClient(lambda name, ms: _text("Данас причамо о буџету."))
    text = pipeline.run(_tone(2 * MINUTE), client)
    assert "Danas pričamo o budžetu." in text


def test_serbian_can_stay_in_cyrillic(pipeline, monkeypatch):
    monkeypatch.setenv("SERBIAN_LATIN", "false")
    config.get_settings.cache_clear()
    client = FakeClient(lambda name, ms: _text("Данас причамо о буџету."))
    text = pipeline.run(_tone(2 * MINUTE), client)
    assert "Данас причамо о буџету." in text


def test_the_script_chosen_in_settings_comes_before_what_env_says(pipeline):
    """The switch is on the page's Settings tab too; ``.env`` here says Latin."""
    db.init_db()
    db.set_preference(config.PREFERENCE_SERBIAN_LATIN, config.PREFERENCE_OFF)
    client = FakeClient(lambda name, ms: _text("Данас причамо о буџету."))

    assert "Данас причамо о буџету." in pipeline.run(_tone(2 * MINUTE), client)

    db.set_preference(config.PREFERENCE_SERBIAN_LATIN, config.PREFERENCE_ON)

    assert "Danas pričamo o budžetu." in pipeline.run(_tone(2 * MINUTE), client)


def test_an_oversized_chunk_fails_before_any_request(tmp_path, monkeypatch):
    class BigSegment:
        def export(self, path, **kwargs):
            Path(path).write_bytes(b"x" * 2048)

    monkeypatch.setattr(transcribe, "MAX_SEGMENT_SIZE_MB", 0.001)
    with pytest.raises(transcribe.TranscriptionError, match="too large"):
        transcribe._export_chunk(BigSegment(), tmp_path, "chunk_000")
    assert not (tmp_path / "chunk_000.mp3").exists()


def test_untimed_text_gets_approximate_times_and_notes_in_place():
    pieces = [
        {"start": 0.0, "duration": 300.0, "text": "A. B. C. D. E. F. G. H."},
        {"start": 300.0, "duration": 300.0, "text": "Second chunk starts."},
    ]
    notes = [
        {"time": 10.0, "description": "Title slide"},
        {"time": 200.0, "description": "Budget slide"},
        {"time": 310.0, "description": "Roadmap slide"},
    ]
    out = transcribe.build_untimed_transcript(pieces, visual_notes=notes)

    assert out.split("\n\n") == [
        "(~0:00) A. B. C. D.",
        "🖥️ (0:10) Title slide",
        "(~2:30) E. F. G. H.",
        "🖥️ (3:20) Budget slide",
        "(~5:00) Second chunk starts.",
        "🖥️ (5:10) Roadmap slide",
    ]


def test_untimed_partial_transcript_marks_where_it_stops():
    pieces = [{"start": 0.0, "duration": 300.0, "text": "Done part."}]
    notes = [{"time": 400.0, "description": "Later slide"}]
    out = transcribe.build_untimed_transcript(
        pieces, visual_notes=notes, missing=(300.0, 720.0, "OpenAI credit exhausted.")
    )
    lines = out.split("\n\n")

    assert lines[0] == "(~0:00) Done part."
    assert lines[1].startswith("⚠️ (5:00–12:00) Not transcribed: OpenAI credit")
    assert lines[2] == "🖥️ (6:40) Later slide"


def test_a_failed_half_keeps_the_other_half_and_resumes_there(pipeline):
    audio = _tone(5 * MINUTE)

    def first_try(name, ms):
        if name == "chunk_000":
            return _text("Truncated", tokens=2048)
        if name == "chunk_000b":
            raise _server_error()
        return _text(f"Complete {name}.")

    # No chunk is complete yet, so this is a plain failure, not a partial run.
    with pytest.raises(TranscriptionError):
        pipeline.run(audio, FakeClient(first_try))

    second = FakeClient(lambda name, ms: _text(f"Complete {name}."))
    text = pipeline.run(audio, second)

    # Neither the capped whole nor the finished first half is paid for again.
    assert [name for name, _ in second.calls] == ["chunk_000b"]
    assert "Complete chunk_000a." in text and "Complete chunk_000b." in text


def test_an_answer_that_keeps_hitting_the_cap_is_split_only_once(pipeline):
    client = FakeClient(lambda name, ms: _text(f"Loop {name}", tokens=2048))
    text = pipeline.run(_tone(5 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_000a",
        "chunk_000b",
    ]
    # What still ends at the cap is said, not silently kept.
    assert text.count("stopped writing at its length limit") == 2


def test_an_unexpected_failure_still_leaves_a_partial_transcript(pipeline, monkeypatch):
    def broken_export(segment, temp_folder, name):
        if name == "chunk_001":
            raise RuntimeError("encoder crashed")
        return _fake_export(segment, temp_folder, name)

    monkeypatch.setattr(transcribe, "_export_chunk", broken_export)
    with pytest.raises(IncompleteTranscriptionError, match="encoder crashed"):
        pipeline.run(_tone(12 * MINUTE), FakeClient(lambda n, ms: _text("Said.")))
    assert "Not transcribed" in pipeline.output.read_text(encoding="utf-8")


def test_a_partial_run_keeps_the_account_error_as_its_cause(pipeline):
    def refused_later(name, ms):
        if name == "chunk_001":
            raise _rate_limit_error("credit_balance_exhausted")
        return _text("Said.")

    with pytest.raises(IncompleteTranscriptionError) as stopped:
        pipeline.run(_tone(12 * MINUTE), FakeClient(refused_later))
    assert isinstance(stopped.value.__cause__, OpenAIAccountError)


def test_timed_partial_puts_later_notes_below_the_marker(pipeline):
    def answer(name, ms):
        if name == "chunk_001":
            raise _server_error()
        segment = SimpleNamespace(start=1.0, end=2.0, text=" Hello. ")
        return _text("unused", segments=[segment])

    notes = [
        {"time": 30.0, "description": "Early slide"},
        {"time": 700.0, "description": "Late slide"},
    ]
    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(
            _tone(12 * MINUTE),
            FakeClient(answer),
            model="whisper-1",
            visual_notes=notes,
        )
    lines = pipeline.output.read_text(encoding="utf-8").strip().split("\n\n")

    assert lines[0] == "(0:01) Hello."
    assert lines[1] == "🖥️ (0:30) Early slide"
    assert lines[2].startswith("⚠️")
    assert lines[3] == "🖥️ (11:40) Late slide"


def test_a_failing_checkpoint_save_does_not_fail_the_run(pipeline, monkeypatch):
    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpoints.tempfile, "mkstemp", full_disk)
    text = pipeline.run(_tone(2 * MINUTE), FakeClient(lambda n, ms: _text("Said.")))
    assert "Said." in text


def test_runs_use_their_own_scratch_folders(pipeline):
    seen = []

    def answer(name, ms):
        seen.append(name)
        return _text("Said.")

    pipeline.run(_tone(2 * MINUTE), FakeClient(answer))
    temp_dir = config.get_settings().temp_dir
    # Nothing shared is left behind (two tabs used to share temp/segments).
    assert not list(temp_dir.glob("segments*"))


def test_progress_counts_finished_chunks(pipeline):
    reports = []
    pipeline.run(
        _tone(12 * MINUTE),
        FakeClient(lambda n, ms: _text("Said.")),
        progress_callback=reports.append,
    )
    progress = [r["progress"] for r in reports if r["status"] == "progress"]
    # Reported before each request: nothing is finished when part 1 starts.
    assert progress == [0.0, 1 / 3, 2 / 3]
    assert reports[-1]["status"] == "complete"


def test_the_time_left_starts_from_the_typical_speed_and_counts_unsent_audio(
    pipeline,
):
    reports = []

    def failing(name, ms):
        if name == "chunk_001":
            raise _server_error()
        return _text(f"Said in {name}.")

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(
            _tone(12 * MINUTE), FakeClient(failing), progress_callback=reports.append
        )

    first = next(r for r in reports if r["status"] == "progress")
    # Twelve minutes at 2.3 s a minute, before any part of this run is back.
    assert first["remaining_seconds"] == pytest.approx(
        12 * config.OPENAI_SECONDS_PER_AUDIO_MINUTE
    )
    assert first["message"] == "Transcribing part 1 of 3… about 0:30 left"

    reports.clear()
    pipeline.run(
        _tone(12 * MINUTE),
        FakeClient(lambda name, ms: _text(f"Said in {name}.")),
        progress_callback=reports.append,
    )

    resumed = next(r for r in reports if r["status"] == "progress")
    # The saved first part is not sent again, so only seven minutes are left.
    assert resumed["message"] == "Transcribing part 2 of 3… about 0:15 left"


def test_the_time_left_follows_the_parts_this_run_has_got_back():
    # Two five-minute parts took 20 s and 40 s: a tenth of the audio's length.
    answered = [(20.0, 300.0), (40.0, 300.0)]

    assert transcribe.estimate_remaining(answered, 420.0) == pytest.approx(42.0)
    assert transcribe.estimate_remaining([], 600.0) == pytest.approx(23.0)
    assert transcribe.format_remaining(42.0) == "about 0:40 left"
    assert transcribe.format_remaining(93.0) == "about 1:35 left"
    assert transcribe.format_remaining(3725.0) == "about 1:02:05 left"
    # Never "0:00 left" while a part is still out.
    assert transcribe.format_remaining(0.4) == "about 0:05 left"


@pytest.mark.parametrize(
    ("seconds", "clock"), [(0.4, "0:05"), (93.0, "1:35"), (3725.0, "1:02:05")]
)
def test_the_page_can_find_the_time_left_in_a_message(seconds, clock):
    # The page counts the figure down in the browser between two estimates; if
    # the wording changed without the pattern, it would quietly stop counting.
    message = (
        f"Transcribing part 2 of 9… {transcribe.format_remaining(seconds)}"
        ", then the check with local Whisper"
    )

    found = re.search(config.REMAINING_PATTERN, message)

    assert found is not None
    assert found.group(1) == clock


def test_the_time_left_says_when_a_local_check_follows(pipeline):
    reports = []

    pipeline.run(
        _tone(2 * MINUTE),
        FakeClient(lambda name, ms: _text("Good morning everyone.", tokens=10)),
        progress_callback=reports.append,
        verify=(_whisper(), "base"),
    )

    first = next(r for r in reports if r["status"] == "progress")
    assert first["message"] == (
        "Transcribing part 1 of 1… about 0:05 left, then the check with local Whisper"
    )


def test_a_run_reports_the_tokens_and_cost_it_used(pipeline):
    pipeline.run(
        _tone(12 * MINUTE), FakeClient(lambda n, ms: _text("Said.", tokens=200))
    )
    spent = pipeline.spent[-1]

    assert spent["requests"] == 3
    assert (spent["input_tokens"], spent["output_tokens"]) == (3_000, 600)
    # gpt-4o-transcribe: $2.50 / 1M input, $10 / 1M output.
    assert spent["cost_usd"] == pytest.approx((3_000 * 2.5 + 600 * 10) / 1e6)
    assert spent["estimated"] is False
    assert spent["seconds"] == pytest.approx(12 * 60, abs=1)


def test_the_capped_answer_that_was_split_is_counted_too(pipeline):
    def answer(name, ms):
        if name == "chunk_000":
            return _text("Truncated", tokens=2048)
        return _text("Complete.", tokens=500)

    pipeline.run(_tone(5 * MINUTE), FakeClient(answer))
    spent = pipeline.spent[-1]

    assert spent["requests"] == 3
    assert spent["output_tokens"] == 2048 + 500 + 500


def test_a_resumed_run_counts_what_its_first_attempt_paid(pipeline):
    audio = _tone(12 * MINUTE)

    def failing(name, ms):
        if name == "chunk_002":
            raise _server_error()
        return _text("Said.", tokens=100)

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(audio, FakeClient(failing))
    pipeline.run(audio, FakeClient(lambda n, ms: _text("Said.", tokens=100)))

    # Two chunks paid in the first attempt, one in the second: the transcript
    # cost all three.
    assert pipeline.spent[-1]["requests"] == 3
    assert pipeline.spent[-1]["output_tokens"] == 300


def test_the_recording_length_is_reported_even_when_a_chunk_is_resent(pipeline):
    def answer(name, ms):
        return _text("Capped", tokens=2048) if name == "chunk_000" else _text("Ok.")

    pipeline.run(_tone(5 * MINUTE), FakeClient(answer))
    spent = pipeline.spent[-1]

    assert spent["audio_seconds"] == pytest.approx(300, abs=1)
    assert spent["seconds"] == pytest.approx(600, abs=2)  # audio sent: 5:00 + 2 halves


def test_a_chunk_saved_before_cost_recording_is_estimated_not_free(pipeline):
    audio = _tone(12 * MINUTE)

    def failing(name, ms):
        if name == "chunk_002":
            raise _server_error()
        return _text("Said.")

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(audio, FakeClient(failing))
    # Strip the usage from the saved chunks, as an older version wrote them.
    checkpoint = transcribe.checkpoint_dir(
        checkpoints.file_digest(pipeline.source), config.DEFAULT_MODEL
    )
    for path in checkpoint.glob("chunk_*.json"):
        saved = checkpoints.load(checkpoint, path.stem)
        for piece in saved["pieces"]:
            piece.pop("usage", None)
        checkpoints.save(checkpoint, path.stem, saved)

    pipeline.run(audio, FakeClient(lambda n, ms: _text("Said.")))
    spent = pipeline.spent[-1]

    assert spent["requests"] == 3
    assert spent["estimated"] is True
    assert spent["cost_usd"] > 0.02  # two restored 5-minute chunks at ~$0.006/min


def test_a_partial_run_reports_what_it_paid_including_a_split_chunk(pipeline):
    def answer(name, ms):
        if name == "chunk_001":
            return _text("Capped", tokens=2048)
        if name == "chunk_001b":
            raise _server_error()
        return _text("Said.", tokens=100)

    with pytest.raises(IncompleteTranscriptionError) as stopped:
        pipeline.run(_tone(12 * MINUTE), FakeClient(answer))

    # chunk_000, the capped chunk_001 and its finished first half were paid.
    assert stopped.value.spent["requests"] == 3
    assert stopped.value.spent["output_tokens"] == 100 + 2048 + 100


def test_the_script_the_model_returned_is_kept_by_default(monkeypatch):
    # Macedonian colleagues use the app too; their Cyrillic must not be
    # rewritten in Serbian Latin unless someone asks for it.
    monkeypatch.delenv("SERBIAN_LATIN", raising=False)
    config.get_settings.cache_clear()
    assert config.get_settings().serbian_latin is False


def test_a_split_saved_before_cost_recording_is_estimated_on_resume(pipeline):
    audio = _tone(12 * MINUTE)

    def first_try(name, ms):
        if name == "chunk_001":
            return _text("Capped", tokens=2048)
        if name == "chunk_001b":
            raise _server_error()
        return _text("Said.")

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(audio, FakeClient(first_try))
    # Strip the usage from the split marker and its finished half, as the
    # version before cost recording wrote them.
    checkpoint = transcribe.checkpoint_dir(
        checkpoints.file_digest(pipeline.source), config.DEFAULT_MODEL
    )
    for name in ("part_001", "part_001a"):
        saved = checkpoints.load(checkpoint, name)
        saved.pop("usage", None)
        for piece in saved.get("pieces", []):
            piece.pop("usage", None)
        checkpoints.save(checkpoint, name, saved)

    pipeline.run(audio, FakeClient(lambda n, ms: _text("Said.")))
    spent = pipeline.spent[-1]

    # chunk_000, the capped chunk_001 and half a (both estimated), then half b
    # and chunk_002.
    assert spent["requests"] == 5
    assert spent["estimated"] is True


def test_a_partial_run_reports_the_length_it_covers_not_the_audio_sent(pipeline):
    def answer(name, ms):
        if name == "chunk_001":
            return _text("Capped", tokens=2048)
        if name == "chunk_001b":
            raise _server_error()
        return _text("Said.")

    with pytest.raises(IncompleteTranscriptionError) as stopped:
        pipeline.run(_tone(12 * MINUTE), FakeClient(answer))

    # The partial transcript ends where chunk_001 starts, at 5:00.
    assert stopped.value.spent["audio_seconds"] == pytest.approx(300, abs=1)


def test_a_first_chunk_that_fails_after_a_split_still_reports_what_it_paid(pipeline):
    def answer(name, ms):
        if name == "chunk_000":
            return _text("Capped", tokens=2048)
        if name == "chunk_000b":
            raise _server_error()
        return _text("Said.")

    with pytest.raises(TranscriptionError) as stopped:
        pipeline.run(_tone(5 * MINUTE), FakeClient(answer))

    assert not isinstance(stopped.value, IncompleteTranscriptionError)
    assert stopped.value.spent["requests"] == 2  # the capped answer and half a


# --- only part of the recording ----------------------------------------------------


def test_a_chosen_stretch_is_the_only_audio_sent(pipeline):
    # Five minutes of sound need about as many words as speech has, or the
    # only part is sent again (see the tests of a part with nothing to
    # compare with).
    client = FakeClient(lambda name, ms: _text(f"Said in {name}. " + _speech(600)))

    text = pipeline.run(_tone(10 * MINUTE), client, span=(120.0, 420.0))

    # Five minutes from 2:00 to 7:00: one chunk, on the recording's timeline.
    assert client.calls == [("chunk_000", 5 * MINUTE)]
    assert text.startswith(
        "⏭️ Transcribed 2:00–7:00 of the recording; the rest was left out."
    )
    assert "(~2:00) Said in chunk_000." in text
    assert pipeline.spent[-1]["audio_seconds"] == 300.0
    # Its saved parts are kept apart from the whole recording's.
    digest = checkpoints.file_digest(pipeline.source)
    assert transcribe.saved_chunk_count(digest, config.DEFAULT_MODEL, (120, 420)) == 1
    assert transcribe.saved_chunk_count(digest, config.DEFAULT_MODEL) == 0


def test_a_stretch_is_cut_within_its_own_ends():
    audio = _tone(12 * MINUTE)

    bounds = transcribe._chunk_bounds(audio, 5 * MINUTE, (MINUTE, 11 * MINUTE))

    assert bounds[0][0] == MINUTE and bounds[-1][1] == 11 * MINUTE
    assert len(bounds) == 2
    assert all(end > start for start, end in bounds)
    assert all(bounds[i][1] == bounds[i + 1][0] for i in range(len(bounds) - 1))


def test_the_pause_search_stops_at_the_stretch_s_end():
    # Digital silence just past the end of the stretch would be the quietest
    # moment near the five-minute mark (a cut there was absorbed by the tail
    # merge, but it was sound the owner left out deciding the cut); the cut
    # must fall on the pause inside the stretch instead.
    audio = (
        _tone(291_500)
        + (_tone(1000) - 30)
        + _tone(12_500)
        + AudioSegment.silent(duration=5000)
        + _tone(290_000)
    )

    bounds = transcribe._chunk_bounds(audio, 5 * MINUTE, (0, 305_000))

    assert len(bounds) == 2
    assert abs(bounds[0][1] - 292_000) <= 500
    assert bounds[-1][1] == 305_000


def test_parts_of_the_whole_recording_serve_a_stretch_with_the_same_start(pipeline):
    # A run of the whole recording stopped at its third part; the owner leaves
    # the tail out and starts again: the two finished parts have the same
    # boundaries and must not be paid for twice.
    def failing(name, ms):
        if name == "chunk_002":
            raise _rate_limit_error("insufficient_quota")
        return _text(f"Said in {name}.")

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(_tone(15 * MINUTE), FakeClient(failing))

    again = FakeClient(lambda name, ms: _text("Paid again."))
    text = pipeline.run(_tone(15 * MINUTE), again, span=(0.0, 660.0))

    # Only the stretch's own last part, 10:00–11:00, is sent.
    assert [name for name, _ in again.calls] == ["chunk_002"]
    assert again.calls[0][1] == pytest.approx(MINUTE, abs=250)
    assert "Said in chunk_000." in text and "Said in chunk_001." in text
    assert "Paid again." in text
    assert pipeline.spent[-1]["requests"] == 3  # the two the first run paid, plus one
    digest = checkpoints.file_digest(pipeline.source)
    assert transcribe.saved_chunk_count(digest, config.DEFAULT_MODEL, (0, 660)) == 3
    assert transcribe.saved_chunk_count(digest, config.DEFAULT_MODEL) == 2
    assert transcribe.saved_parts_within(digest, config.DEFAULT_MODEL, (0, 660)) == 2


def test_a_stretch_with_another_start_borrows_nothing(pipeline):
    def failing(name, ms):
        if name == "chunk_002":
            raise _rate_limit_error("insufficient_quota")
        return _text("Said.")

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(_tone(15 * MINUTE), FakeClient(failing))

    shifted = FakeClient(lambda name, ms: _text("Said."))
    pipeline.run(_tone(15 * MINUTE), shifted, span=(60.0, 660.0))

    # 1:00–11:00 is cut at 6:00, not 5:00 and 10:00: nothing matches.
    assert [ms for _, ms in shifted.calls] == pytest.approx(
        [5 * MINUTE, 5 * MINUTE], abs=250
    )
    digest = checkpoints.file_digest(pipeline.source)
    # One of the whole recording's parts lies within the stretch, so the hint
    # may mention saved parts; the run itself reuses only matching boundaries.
    assert transcribe.saved_parts_within(digest, config.DEFAULT_MODEL, (60, 660)) == 1


def test_an_empty_stretch_is_refused_before_any_request(pipeline):
    client = FakeClient(lambda name, ms: _text("x"))

    with pytest.raises(TranscriptionError, match="Nothing to transcribe"):
        pipeline.run(_tone(MINUTE), client, span=(30.0, 30.5))

    assert client.calls == []


def test_a_partial_stretch_counts_from_its_own_start(pipeline):
    def failing(name, ms):
        if name == "chunk_001":
            raise _rate_limit_error("insufficient_quota")
        return _text("Said.")

    with pytest.raises(IncompleteTranscriptionError) as stopped:
        pipeline.run(_tone(22 * MINUTE), FakeClient(failing), span=(60.0, 1260.0))

    # One five-minute chunk (cut in a pause near its end) of the stretch is done.
    assert stopped.value.spent["audio_seconds"] == pytest.approx(300.0, abs=11)
    text = pipeline.output.read_text(encoding="utf-8")
    assert text.startswith("⏭️ Transcribed 1:00–21:00 of the recording")
    assert "–21:00)" in text  # the missing part ends where the stretch does


def test_the_local_engine_cuts_the_stretch_out_and_keeps_the_recording_s_times(
    tmp_path, monkeypatch
):
    cuts = []
    seen = []

    def fake_to_wav(source, target, start=None, duration=None):
        cuts.append((start, duration))
        target.write_bytes(b"the cut")
        return target

    class Model:
        def transcribe(self, path, vad_filter):
            seen.append(Path(path).read_bytes())
            segments = [SimpleNamespace(start=0.0, end=2.0, text=" Hello there.")]
            return iter(segments), SimpleNamespace(duration=120.0)

    monkeypatch.setattr(transcribe, "to_wav", fake_to_wav)
    output = tmp_path / "out.txt"

    transcribe.transcribe_local(
        tmp_path / "meeting.wav", output, Model(), span=(600.0, 720.0)
    )

    assert cuts == [(600.0, 120.0)]
    assert seen == [b"the cut"]
    text = output.read_text(encoding="utf-8")
    assert text.startswith("⏭️ Transcribed 10:00–12:00 of the recording")
    assert "(10:00) Hello there." in text
    assert not list(config.get_settings().temp_dir.glob("stretch-*.wav"))


# --- a thin answer: part of a chunk missing, no error ----------------------------


def _speech(words: int, start: int = 0) -> str:
    # Distinct words, so a sentence can be told apart from a repeat of it.
    return " ".join(f"w{start + i}" for i in range(words)) + "."


def _thin_answer(name, ms):
    # Two full chunks at 120 words/min; the third comes back almost empty, as
    # chunk 08 of the owner's 52-minute presentation did (1 word/min).
    if name == "chunk_002":
        return _text("almost nothing here.", tokens=5)
    if name.startswith("chunk_002"):
        return _text(_speech(300), tokens=400)
    return _text(_speech(600), tokens=800)


def test_a_thin_answer_is_split_and_the_halves_replace_it(pipeline):
    client = FakeClient(_thin_answer)
    text = pipeline.run(_tone(15 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_001",
        "chunk_002",
        "chunk_002a",
        "chunk_002b",
    ]
    assert "almost nothing here" not in text
    assert "⚠️" not in text
    records = pipeline.spent[-1]["chunks"]
    assert [r["part"] for r in records] == ["000", "001", "002a", "002b"]
    assert [r["index"] for r in records] == [0, 1, 2, 2]
    assert not any(r["thin"] or r["capped"] for r in records)
    assert records[0]["words_per_min"] == pytest.approx(120, abs=5)
    assert transcribe.describe_flagged(records) is None
    # The thin answer was paid for and is counted with the halves.
    assert pipeline.spent[-1]["requests"] == 5


def test_a_half_that_is_still_thin_is_kept_and_marked(pipeline):
    def still_thin(name, ms):
        if name.startswith("chunk_002"):
            return _text("almost nothing here.", tokens=5)
        return _text(_speech(600), tokens=800)

    client = FakeClient(still_thin)
    text = pipeline.run(_tone(15 * MINUTE), client)

    assert [name for name, _ in client.calls][-3:] == [
        "chunk_002",
        "chunk_002a",
        "chunk_002b",
    ]
    # Both halves are kept, each with a line that says it may be incomplete.
    assert text.count("almost nothing here.") == 2
    assert text.count("came back with far fewer words than expected") == 2
    assert "against about 120 in the rest" in text
    records = pipeline.spent[-1]["chunks"]
    assert [r["thin"] for r in records] == [False, False, True, True]
    assert records[2]["typical_words_per_min"] == 120
    warning = transcribe.describe_flagged(records)
    assert warning.startswith("Speech may be missing in 2 part(s) — ")
    assert warning.count("(1 words/min against about 120)") == 2
    assert warning.endswith("The transcript marks them ⚠️.")


def test_a_quiet_recording_is_never_judged(pipeline):
    # A recording with little speech (2 words/min throughout) has no typical
    # rate worth a comparison, so an empty chunk is not re-sent. Its parts do
    # vote, so it is not a part with nothing to compare with either.
    quiet = FakeClient(
        lambda n, ms: _text("" if n == "chunk_002" else _speech(10), tokens=20)
    )
    pipeline.run(_tone(15 * MINUTE), quiet)
    assert [name for name, _ in quiet.calls] == ["chunk_000", "chunk_001", "chunk_002"]
    assert "⚠️" not in pipeline.output.read_text(encoding="utf-8")


# --- a part with nothing to compare with: held against slow speech ---------------
#
# A 2:17 phone call (2026-12-16) was one part: it came back with 17 words for
# 98 s of speech (10 words/min) and no warning, where four models gave 134–147.
# The guard compares a part with the run's others, and there were none.


def _alone(words: int):
    """Answer the only part with ``words`` words, each half with 300 (120 a minute)."""

    def answer(name, ms):
        if name == "chunk_000":
            return _text(_speech(words), tokens=words)
        return _text(_speech(300, start=1_000), tokens=400)

    return answer


@pytest.mark.parametrize(
    ("words", "sent_again"),
    [
        (50, True),  # 10 words/min of speech, the phone call's rate
        (275, True),  # 55: under three quarters of slow speech (60)
        (325, False),  # 65: slow, and above the bar
        (425, False),  # 85: the slowest whole answer measured, a phone call
    ],
)
def test_an_only_part_is_held_against_slow_speech(pipeline, words, sent_again):
    client = FakeClient(_alone(words))
    text = pipeline.run(_tone(5 * MINUTE), client)

    calls = [name for name, _ in client.calls]
    assert calls == (
        ["chunk_000", "chunk_000a", "chunk_000b"] if sent_again else ["chunk_000"]
    )
    assert "⚠️" not in text
    records = pipeline.spent[-1]["chunks"]
    assert not any(r["thin"] for r in records)
    notices = runs.run_warnings(pipeline.spent[-1])
    if not sent_again:
        assert notices == []
        assert "typical_words_per_min" not in records[0]
        return
    # The halves were judged against the same bar, and the row says so.
    assert all(r["alone"] and r["typical_words_per_min"] == 80 for r in records)
    assert records[0]["sent_again"]["reason"] == "thin"
    assert records[0]["sent_again"]["words"] == words
    assert notices == [
        (
            "info",
            "Part 0:00–5:00 had no other part to compare with and came back with "
            f"{words} words ({words / 5:.0f} a minute of speech, where even slow "
            "speech has about 80), so it was sent again in two halves, which came "
            "back with 600 words.",
        )
    ]


def test_an_only_part_that_stays_thin_is_marked_and_named(pipeline):
    client = FakeClient(lambda name, ms: _text("can you hear me now?", tokens=5))
    text = pipeline.run(_tone(5 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_000a",
        "chunk_000b",
    ]
    assert text.count("where even slow speech has about 80), so speech here") == 2
    assert "in the rest" not in text
    records = pipeline.spent[-1]["chunks"]
    assert [r["thin"] for r in records] == [True, True]
    notices = runs.run_warnings(pipeline.spent[-1])
    assert [level for level, _ in notices] == ["info", "warning"]
    assert notices[0][1].startswith(
        "Part 0:00–5:00 had no other part to compare with and came back with 5 "
        "words (1 a minute of speech"
    )
    assert notices[0][1].endswith("which came back with 10 words.")
    assert notices[1][1].startswith("Speech may be missing in 2 part(s) — 0:00–")
    assert (
        notices[1][1].count(
            "(2 words/min against about 80 for slow speech, no other part to compare "
            "with)"
        )
        == 2
    )


def test_an_only_part_with_little_speech_is_taken_as_it_is(pipeline):
    # 20 s of speech in a minute and a half: two words say nothing about it.
    audio = _tone(20_000) + AudioSegment.silent(duration=70_000, frame_rate=16000)
    client = FakeClient(lambda name, ms: _text("hello there.", tokens=3))
    pipeline.run(audio, client)

    assert [name for name, _ in client.calls] == ["chunk_000"]
    assert runs.run_warnings(pipeline.spent[-1]) == []


def test_a_part_whose_others_hold_too_little_speech_has_nothing_to_compare_with(
    pipeline,
):
    # The second part is a silent tail: it does not vote, so the first is held
    # against slow speech, as if it were the only one.
    audio = _tone(5 * MINUTE) + AudioSegment.silent(
        duration=4 * MINUTE, frame_rate=16000
    )

    def answer(name, ms):
        if name == "chunk_001":
            return _text("", tokens=1)
        return _alone(10)(name, ms)

    client = FakeClient(answer)
    pipeline.run(audio, client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_001",
        "chunk_000a",
        "chunk_000b",
    ]
    records = pipeline.spent[-1]["chunks"]
    assert [r["part"] for r in records] == ["000a", "000b", "001"]
    assert records[0]["alone"] and not records[0]["thin"]


@pytest.mark.parametrize("part", ["002", "000"])  # judged at once, or at the end
@pytest.mark.parametrize(
    ("words", "sent_again"),
    [
        # Two real parts that had lost speech came back at 0.56 and 0.68 of
        # their run's typical rate, above the half the guard used to ask for.
        (342, True),  # 68 words/min against 120: 0.57
        (420, True),  # 84 words/min against 120: 0.70
        (540, False),  # 108 words/min against 120: 0.90, ordinary slower speech
    ],
)
def test_a_part_a_third_short_is_sent_again_and_slower_speech_is_not(
    pipeline, part, words, sent_again
):
    def answer(name, ms):
        if name == f"chunk_{part}":
            return _text(_speech(words), tokens=words)
        # 120 words/min everywhere else, the halves of a split part included.
        return _text(_speech(300 if name[-1].isalpha() else 600), tokens=400)

    client = FakeClient(answer)
    pipeline.run(_tone(15 * MINUTE), client)

    calls = [name for name, _ in client.calls]
    assert calls[:3] == ["chunk_000", "chunk_001", "chunk_002"]
    assert calls[3:] == ([f"chunk_{part}a", f"chunk_{part}b"] if sent_again else [])
    records = pipeline.spent[-1]["chunks"]
    assert not any(r["thin"] for r in records)


# --- a looped answer: the model repeats itself instead of transcribing -----------


_LOOP = "So whenever you change any data please tell me in the chat. Correct? Yes."


def _looped(words: int = 250, repeats: int = 10) -> str:
    # The shape of the 2026-11-19 call: normal speech, then one sentence over
    # and over where the rest of the part should have been.
    return _speech(words) + " " + " ".join([_LOOP] * repeats)


def test_ordinary_speech_does_not_repeat_and_a_loop_does():
    assert transcribe.repeat_share(_speech(600)) == 0.0
    assert not transcribe.is_looped(_speech(600))
    # Real speech repeats short phrases ("yes, yes", a question asked twice).
    chatty = (
        _speech(300)
        + " Yes, yes. Can you hear me? Can you hear me? "
        + _speech(300, start=300)
    )
    assert transcribe.repeat_share(chatty) < config.LOOP_REPEAT_SHARE
    assert not transcribe.is_looped(chatty)

    assert transcribe.repeat_share(_looped()) > 0.2
    assert transcribe.is_looped(_looped())
    # One word a hundred times is a loop as well.
    assert transcribe.is_looped(_speech(200) + " file" * 100)
    # Case and punctuation do not hide a repeat.
    assert transcribe.repeat_share("A b c d e f g h. a, B c D e f g h!") > 0


def test_a_short_answer_is_never_judged_a_loop():
    short = " ".join(["Thank you."] * 20)
    assert len(short.split()) < config.LOOP_MIN_WORDS
    assert not transcribe.is_looped(short)
    assert transcribe.repeat_share("too short") == 0.0


def _loop_answer(name, ms):
    if name == "chunk_001":
        return _text(_looped(), tokens=600)
    if name.startswith("chunk_001"):
        return _text(_speech(300, start=1_000), tokens=400)
    return _text(_speech(600), tokens=800)


def test_a_looped_answer_is_split_and_the_halves_replace_it(pipeline, caplog):
    client = FakeClient(_loop_answer)
    with caplog.at_level("WARNING"):
        text = pipeline.run(_tone(15 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_001",
        "chunk_001a",
        "chunk_001b",
        "chunk_002",
    ]
    assert _LOOP not in text
    assert "⚠️" not in text
    records = pipeline.spent[-1]["chunks"]
    assert [r["part"] for r in records] == ["000", "001a", "001b", "002"]
    assert not any(r["looped"] for r in records)
    assert all(r["repeat_share"] == 0.0 for r in records)
    assert transcribe.describe_flagged(records) is None
    assert "Part 001 repeats itself" in caplog.text
    # The looped answer was paid for and is counted with the halves.
    assert pipeline.spent[-1]["requests"] == 5


def test_a_half_that_still_loops_is_kept_and_marked(pipeline):
    def still_looping(name, ms):
        if name.startswith("chunk_001"):
            return _text(_looped(), tokens=600)
        return _text(_speech(600), tokens=800)

    client = FakeClient(still_looping)
    text = pipeline.run(_tone(15 * MINUTE), client)

    # Split once, never again: both halves are kept with a line each.
    assert [name for name, _ in client.calls][1:4] == [
        "chunk_001",
        "chunk_001a",
        "chunk_001b",
    ]
    assert len(client.calls) == 5
    assert text.count("The model repeated itself here") == 2
    records = pipeline.spent[-1]["chunks"]
    assert [r["looped"] for r in records] == [False, True, True, False]
    warning = transcribe.describe_flagged(records)
    assert warning.startswith("Speech may be missing in 2 part(s) — ")
    assert warning.count("repeated text") == 2


def test_a_thin_split_is_resumed_without_paying_for_the_thin_answer_again(pipeline):
    audio = _tone(15 * MINUTE)

    def first_try(name, ms):
        if name == "chunk_002b":
            raise _server_error()
        return _thin_answer(name, ms)

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(audio, FakeClient(first_try))

    second = FakeClient(_thin_answer)
    pipeline.run(audio, second)

    assert [name for name, _ in second.calls] == ["chunk_002b"]
    # Two full chunks, the thin answer, and its two halves.
    assert pipeline.spent[-1]["requests"] == 5


# --- the first part: nothing before it to compare with ---------------------------
#
# A real 15-minute stand-up (2026-11-15) came back with 5 words for its first
# 4:50 and no warning: a part is compared with the parts before it, and the
# first one has none. It is judged once the others are back.


def _thin_start(thin: set[str]):
    """Answer the named chunks almost empty, their halves and the rest in full."""

    def answer(name, ms):
        if name in thin:
            return _text("can you hear me now?", tokens=5)
        return _text(_speech(ms // 500), tokens=ms // 400)

    return answer


def test_a_thin_first_part_is_sent_again_once_the_others_are_back(pipeline):
    reports = []
    client = FakeClient(_thin_start({"chunk_000"}))
    text = pipeline.run(_tone(15 * MINUTE), client, progress_callback=reports.append)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_001",
        "chunk_002",
        "chunk_000a",
        "chunk_000b",
    ]
    assert "can you hear me now?" not in text
    assert "⚠️" not in text
    records = pipeline.spent[-1]["chunks"]
    assert [r["part"] for r in records] == ["000a", "000b", "001", "002"]
    assert [r["index"] for r in records] == [0, 0, 1, 2]
    assert not any(r["thin"] for r in records)
    # The first answer was paid for too.
    assert pipeline.spent[-1]["requests"] == 5
    again = [
        r["message"] for r in reports if "sending it again" in r.get("message", "")
    ]
    assert again == [
        "Part 1 of 3 came back with far fewer words than the rest — sending it "
        "again in two halves…"
    ]


def test_a_recording_of_two_parts_has_its_first_part_judged_by_the_second(pipeline):
    client = FakeClient(_thin_start({"chunk_000"}))
    pipeline.run(_tone(8 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_001",
        "chunk_000a",
        "chunk_000b",
    ]


def test_a_slow_start_of_several_parts_is_judged_too(pipeline):
    # Two nearly empty parts first (23 and 2 words/min in a real run): the
    # second had only the first to be compared with, and passed as well.
    client = FakeClient(_thin_start({"chunk_000", "chunk_001"}))
    text = pipeline.run(_tone(25 * MINUTE), client)

    assert [name for name, _ in client.calls][5:] == [
        "chunk_000a",
        "chunk_000b",
        "chunk_001a",
        "chunk_001b",
    ]
    assert "can you hear me now?" not in text


def test_a_first_part_that_stays_thin_is_kept_and_marked(pipeline):
    client = FakeClient(_thin_start({"chunk_000", "chunk_000a", "chunk_000b"}))
    text = pipeline.run(_tone(15 * MINUTE), client)

    assert text.count("can you hear me now?") == 2
    assert text.count("came back with far fewer words than expected") == 2
    records = pipeline.spent[-1]["chunks"]
    assert [r["thin"] for r in records] == [True, True, False, False]
    warning = transcribe.describe_flagged(records)
    assert warning.startswith("Speech may be missing in 2 part(s) — 0:00–")


def test_a_silent_start_is_not_sent_again(pipeline, caplog):
    # A recording left running before the meeting: no words there, and no
    # sound either, so there is nothing to ask for twice.
    audio = AudioSegment.silent(duration=5 * MINUTE, frame_rate=16000) + _tone(
        10 * MINUTE
    )
    client = FakeClient(
        lambda name, ms: (
            _text("", tokens=1)
            if name == "chunk_000"
            else _text(_speech(600), tokens=800)
        )
    )
    with caplog.at_level("INFO", logger="transcribe"):
        text = pipeline.run(audio, client)

    assert [name for name, _ in client.calls] == ["chunk_000", "chunk_001", "chunk_002"]
    assert "⚠️" not in text
    assert "only 0.0 s of speech in 299.9 s; too little to judge" in caplog.text


def test_a_half_that_fails_keeps_the_first_answer_marked_and_the_run(pipeline):
    def answer(name, ms):
        if name == "chunk_000b":
            raise _server_error()
        return _thin_start({"chunk_000"})(name, ms)

    client = FakeClient(answer)
    text = pipeline.run(_tone(15 * MINUTE), client)

    # Every other part was already paid for: the run is not thrown away.
    assert text.count("can you hear me now?") == 1
    assert text.count("came back with far fewer words than expected") == 1
    records = pipeline.spent[-1]["chunks"]
    assert [r["thin"] for r in records] == [True, False, False]
    assert records[0]["typical_words_per_min"] == 120
    # The first answer, the half that came back, and the two full parts.
    assert pipeline.spent[-1]["requests"] == 4


def test_a_first_part_being_sent_again_is_resumed_from_its_saved_half(pipeline):
    audio = _tone(15 * MINUTE)

    def stopped(name, ms):
        if name == "chunk_000b":
            # Not an error the run survives: the owner pressed Stop.
            raise KeyboardInterrupt
        return _thin_start({"chunk_000"})(name, ms)

    with pytest.raises(KeyboardInterrupt):
        pipeline.run(audio, FakeClient(stopped))

    second = FakeClient(_thin_start({"chunk_000"}))
    text = pipeline.run(audio, second)

    assert [name for name, _ in second.calls] == ["chunk_000b"]
    assert "can you hear me now?" not in text
    assert pipeline.spent[-1]["requests"] == 5


def test_sound_is_told_from_silence_by_the_parts_that_answered_normally():
    audio = AudioSegment.silent(duration=MINUTE, frame_rate=16000) + _tone(2 * MINUTE)
    spoken = [(MINUTE, 2 * MINUTE)]

    assert not transcribe._holds_sound(audio, (0, MINUTE), spoken)
    assert transcribe._holds_sound(audio, (2 * MINUTE, 3 * MINUTE), spoken)
    # A fifth of the windows is the line: 20 s of sound in 90 s is over it.
    assert transcribe._holds_sound(audio, (40_000, 130_000), spoken)
    assert not transcribe._holds_sound(audio, (0, 70_000), spoken)


def test_every_answered_part_leaves_one_log_line_and_the_plan_is_logged_once(
    pipeline, caplog
):
    import logging

    def answer(name, ms):
        result = _text(_speech(600), tokens=800)
        result._request_id = f"req_{name}"
        return result

    with caplog.at_level(logging.INFO, logger="transcribe"):
        pipeline.run(_tone(10 * MINUTE), FakeClient(answer))

    messages = [record.getMessage() for record in caplog.records]
    plans = [m for m in messages if m.startswith("Chunk plan for meeting.wav with")]
    assert len(plans) == 1
    assert "gpt-4o-transcribe: 2 part(s): 0:00–" in plans[0]
    lines = [m for m in messages if m.startswith("Part 00")]
    assert len(lines) == 2
    assert lines[0].startswith("Part 000 (0:00–")
    assert "answered in" in lines[0]
    assert "800 output tokens" in lines[0]
    assert "600 words, 120 words/min of speech; sound: 299.9 s speech, " in lines[0]
    assert "0.0 s silence, mean -3.0 dBFS; " in lines[0]
    assert (
        "; sent model=gpt-4o-transcribe, response_format=json, language=-, "
        "prompt=-, chunking_strategy=-; request req_chunk_000"
    ) in lines[0]
    assert "thin" not in lines[0] and "capped" not in lines[0]
    records = pipeline.spent[-1]["chunks"]
    assert records[0]["request_id"] == "req_chunk_000"
    assert records[0]["output_tokens"] == 800
    assert records[0]["chars"] == len(_speech(600))


def test_a_capped_answer_is_logged_and_recorded_as_such(pipeline, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="transcribe"):
        pipeline.run(
            _tone(5 * MINUTE),
            FakeClient(lambda name, ms: _text(f"Loop {name}", tokens=2048)),
        )

    lines = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("Part")
    ]
    assert any(
        line.startswith("Part 000 (") and ", capped; sound:" in line for line in lines
    )
    records = pipeline.spent[-1]["chunks"]
    assert [r["capped"] for r in records] == [True, True]
    assert "stopped at the output cap" in transcribe.describe_flagged(records)


def test_parts_saved_by_an_older_version_still_get_a_record():
    pieces = [
        {
            "start": 300.0,
            "duration": 300.0,
            "text": _speech(500),
            "usage": [{"output_tokens": 640}],
            "thin": True,
        }
    ]

    [record] = transcribe.chunk_records(pieces)

    assert record["index"] == 0 and record["part"] is None
    assert (record["start"], record["end"]) == (300.0, 600.0)
    assert record["output_tokens"] == 640
    assert record["words"] == 500 and record["words_per_min"] == 100.0
    assert record["request_id"] is None
    assert record["thin"] and not record["capped"]


def test_a_thin_whisper_1_part_is_marked_among_its_timed_segments(pipeline):
    def answer(name, ms):
        if name.startswith("chunk_001"):
            return _text(
                "x", segments=[SimpleNamespace(start=1.0, end=2.0, text=" x ")]
            )
        words = [
            SimpleNamespace(start=i * 0.5, end=i * 0.5 + 0.4, text=f" w{i} ")
            for i in range(1200)
        ]
        return _text(_speech(1200), segments=words)

    text = pipeline.run(_tone(20 * MINUTE), FakeClient(answer), model="whisper-1")

    # The second 10-minute part answered with one word: split, both halves
    # still thin, each marked at its end among the timed lines.
    assert text.count("came back with far fewer words") == 2
    assert "(10:0" in text


# --- the cross-check against a local Whisper pass ---------------------------------


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel: fixed timed segments."""

    def __init__(self, segments, duration=120.0):
        self.segments = segments
        self.duration = duration
        self.calls = 0

    def transcribe(self, path, vad_filter):
        self.calls += 1
        return iter(self.segments), SimpleNamespace(duration=self.duration)


_SAID = [
    (0.0, 4.0, "Good morning everyone and welcome to the quarterly review."),
    (4.0, 8.0, "Today we look at the numbers for the third quarter."),
    (60.0, 64.0, "Let us move on to the product roadmap for next year."),
    (64.0, 68.0, "The migration to the new platform starts in January."),
    (68.0, 72.0, "Every team gets a dedicated contact for the transition."),
    (72.0, 76.0, "Questions about the timeline go to the programme office."),
    (100.0, 104.0, "That is all for today, thank you for joining."),
]


def _whisper():
    return FakeWhisper([SimpleNamespace(start=s, end=e, text=t) for s, e, t in _SAID])


def _spoken(said, length_ms: int) -> AudioSegment:
    """Sound where ``said`` was spoken, silence elsewhere."""
    audio = AudioSegment.silent(duration=length_ms, frame_rate=16000)
    for start, end, _ in said:
        audio = audio.overlay(
            _tone(int((end - start) * 1000)), position=int(start * 1000)
        )
    return audio


def test_the_local_pass_re_times_the_transcript_and_fills_what_the_api_lacked(
    pipeline,
):
    # The API answer lacks the roadmap part; its second paragraph is stamped
    # by character share near 1:00 although it was spoken at 1:40.
    api_text = (
        "Good morning everyone and welcome to the quarterly review. Today we "
        "look at the numbers for the third quarter. That is all for today, "
        "thank you for joining."
    )
    whisper = _whisper()
    client = FakeClient(lambda n, ms: _text(api_text, tokens=60))

    # 28 s of speech: too little for the only part to be judged thin (two
    # minutes of sound with 22 words would be sent again first).
    audio = _spoken(_SAID, 2 * MINUTE)
    text = pipeline.run(audio, client, verify=(whisper, "base"))

    assert [name for name, _ in client.calls] == ["chunk_000"]

    assert whisper.calls == 1
    lines = text.strip().split("\n\n")
    assert lines[0].startswith("🔍 Checked against a local Whisper pass (base): ")
    assert lines[1].startswith("(0:00) Good morning everyone")
    assert lines[2].startswith("🧩 (1:00) Let us move on to the product roadmap")
    assert "(~" not in text
    verified = pipeline.spent[-1]["verified"]
    assert verified["model"] == "base"
    assert verified["gaps"] == 1 and verified["added_words"] == 38
    assert verified["anchored"] == verified["paragraphs"] == 1
    assert verified["seconds"] >= 0
    assert "chunks" in pipeline.spent[-1]


def test_a_failed_local_pass_leaves_the_paid_transcript_as_it_is(pipeline):
    class Broken:
        def transcribe(self, path, vad_filter):
            raise RuntimeError("model file corrupt")

    client = FakeClient(lambda n, ms: _text("Said in the meeting.", tokens=10))
    text = pipeline.run(_tone(2 * MINUTE), client, verify=(Broken(), "base"))

    assert "(~0:00) Said in the meeting." in text
    assert "🔍" not in text
    verified = pipeline.spent[-1]["verified"]
    assert verified == {"model": "base", "error": "model file corrupt"}


def test_a_model_with_its_own_times_is_not_checked(pipeline):
    whisper = _whisper()
    segment = SimpleNamespace(start=1.0, end=2.0, text=" Hello. ")
    client = FakeClient(lambda n, ms: _text("unused", segments=[segment]))

    text = pipeline.run(
        _tone(2 * MINUTE), client, model="whisper-1", verify=(whisper, "base")
    )

    assert whisper.calls == 0
    assert "(0:01) Hello." in text
    assert "verified" not in pipeline.spent[-1]


def test_a_partial_run_skips_the_check(pipeline):
    whisper = _whisper()

    def failing(name, ms):
        if name == "chunk_001":
            raise _server_error()
        return _text("Said.")

    with pytest.raises(IncompleteTranscriptionError):
        pipeline.run(_tone(12 * MINUTE), FakeClient(failing), verify=(whisper, "base"))

    assert whisper.calls == 0


# --- batched local decoding (opt-in) ---------------------------------------------


def _word(start: float, end: float, word: str) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=end, word=word)


class FakeBatched:
    """Stands in for faster_whisper.BatchedInferencePipeline."""

    def __init__(self, segments, duration=120.0):
        self.segments = segments
        self.duration = duration
        self.kwargs = []

    def transcribe(self, path, **kwargs):
        self.kwargs.append(kwargs)
        return iter(self.segments), SimpleNamespace(duration=self.duration)


def test_a_batched_local_run_splits_each_piece_into_sentences(tmp_path, monkeypatch):
    # One piece of up to 30 s, as batched decoding returns it, with word times.
    piece = SimpleNamespace(
        start=0.0,
        end=7.0,
        text=" Hello there. How are you? Fine thanks",
        words=[
            _word(0.0, 0.5, " Hello"),
            _word(0.6, 1.2, " there."),
            _word(1.5, 2.0, " How"),
            _word(2.1, 2.4, " are"),
            _word(2.5, 3.0, " you?"),
            _word(6.0, 6.5, " Fine"),  # after a pause of three seconds
            _word(6.6, 7.0, " thanks"),
        ],
    )
    batched = FakeBatched([piece])
    wrapped = []

    def wrap(model):
        wrapped.append(model)
        return batched

    monkeypatch.setattr(transcribe, "_batched_pipeline", wrap)
    model = object()
    output, srt = tmp_path / "out.txt", tmp_path / "out.srt"

    transcribe.transcribe_local(
        tmp_path / "meeting.wav",
        output,
        model,
        with_timestamps=True,
        srt_output_file=srt,
        batched=True,
    )

    assert wrapped == [model]
    # Word times, not the pieces' own timestamps: with those, faster-whisper
    # 1.2.1 left out a piece's last sentence.
    assert batched.kwargs == [
        {
            "vad_filter": True,
            "batch_size": config.LOCAL_BATCH_SIZE,
            "word_timestamps": True,
        }
    ]
    cues = [
        cue.splitlines()[1:] for cue in srt.read_text(encoding="utf-8").split("\n\n")
    ]
    assert cues == [
        ["00:00:00,000 --> 00:00:01,200", "Hello there."],
        ["00:00:01,500 --> 00:00:03,000", "How are you?"],
        ["00:00:06,000 --> 00:00:07,000", "Fine thanks"],
    ]


def test_a_long_batched_piece_without_pauses_is_cut_into_short_lines():
    words = [_word(i * 0.5, i * 0.5 + 0.4, f" w{i}") for i in range(50)]  # 25 s

    lines = transcribe._split_by_words(
        SimpleNamespace(start=0.0, end=25.0, text="", words=words)
    )

    assert len(lines) > 2
    assert all(end - start <= 10.0 for start, end, _ in lines)
    said = " ".join(text for *_, text in lines).split()
    assert said == [f"w{i}" for i in range(50)]


def test_a_batched_piece_without_word_times_is_kept_as_it_is():
    piece = SimpleNamespace(start=1.0, end=2.0, text=" Hi.", words=None)

    assert transcribe._split_by_words(piece) == [(1.0, 2.0, " Hi.")]


def test_a_batched_cross_check_goes_through_the_batched_pipeline(pipeline, monkeypatch):
    api_text = (
        "Good morning everyone and welcome to the quarterly review. Today we "
        "look at the numbers for the third quarter. That is all for today, "
        "thank you for joining."
    )
    whisper = _whisper()
    batched = FakeBatched(whisper.segments)
    monkeypatch.setattr(transcribe, "_batched_pipeline", lambda model: batched)
    client = FakeClient(lambda n, ms: _text(api_text, tokens=60))

    text = pipeline.run(
        _tone(2 * MINUTE), client, verify=(whisper, "base"), verify_batched=True
    )

    assert whisper.calls == 0
    assert len(batched.kwargs) == 1
    assert text.startswith("🔍 Checked against a local Whisper pass (base): ")
    assert "🧩 (1:00) Let us move on to the product roadmap" in text


# --- the parts still incomplete, filled from local Whisper over those parts only ----
#
# A 48-minute meeting (2026-11-20) came back with two halves still thin; the
# check with local `medium` that filled them was run by hand over all 48
# minutes. Now the run checks those halves alone, by itself.

# What OpenAI lost: 32 words, more than the 25 a stretch needs to be added.
_LOST = (
    "The board approved the budget for next year after a long discussion about "
    "hiring two engineers and moving the data centre to the new region before "
    "the end of the first quarter."
)


class StretchWhisper:
    """Stands in for a local model run over the stretches cut out of a recording.

    Every stretch gets the same segments, timed from the stretch's own start;
    the length of each stretch it was given is recorded.
    """

    def __init__(self, said):
        self.said = said
        self.lengths: list[float] = []

    def transcribe(self, path, vad_filter):
        length = len(AudioSegment.from_wav(path)) / 1000
        self.lengths.append(length)
        segments = [SimpleNamespace(start=s, end=e, text=t) for s, e, t in self.said]
        return iter(segments), SimpleNamespace(duration=length)


_HEARS_THE_LOSS = [(1.0, 3.0, " almost nothing here."), (20.0, 35.0, f" {_LOST}")]
_HEARS_NOTHING_MORE = [(1.0, 3.0, " almost nothing here.")]


def _still_thin(name, ms):
    # Two full parts at 120 words/min; the third and both its halves come back
    # with three words.
    if name.startswith("chunk_002"):
        return _text("almost nothing here.", tokens=5)
    return _text(_speech(600, start=1_000 * int(name[6:9])), tokens=800)


def _loader(model, loads: list[str]):
    def load():
        loads.append("medium")
        return model

    return (load, "medium")


def _clock(seconds: float) -> str:
    return transcribe._format_clock(seconds)


def test_parts_still_thin_are_filled_from_a_local_pass_over_them_alone(pipeline):
    whisper, loads = StretchWhisper(_HEARS_THE_LOSS), []

    text = pipeline.run(
        _tone(15 * MINUTE), FakeClient(_still_thin), fill=_loader(whisper, loads)
    )

    records = pipeline.spent[-1]["chunks"]
    halves = records[2:]
    assert [r["thin"] for r in records] == [False, False, True, True]
    # The model is loaded once, and given the two halves — 5 of the 15 minutes.
    assert loads == ["medium"]
    assert whisper.lengths == [pytest.approx(r["end"] - r["start"]) for r in halves]
    lines = text.strip().split("\n\n")
    assert lines[0] == (
        "🔍 Local Whisper (medium) checked the 2 part(s) that came back "
        "incomplete from OpenAI: 2 filled with 64 words, marked 🧩."
    )
    for half in halves:
        # The local text where it was spoken, after OpenAI's own few words.
        assert f"🧩 ({_clock(half['start'] + 20)}) The board approved" in text
        assert (
            f"🔍 ({_clock(half['start'])}–{_clock(half['end'])}) This part came "
            "back with far fewer words than expected (1 a minute of speech "
            "against about 120 in the rest). Local Whisper (medium) heard 35 "
            "words here and added the 32 that the OpenAI answer lacked, marked 🧩."
        ) in lines
        assert half["local_check"] == {
            "model": "medium",
            "local_words": 35,
            "added_words": 32,
        }
    assert "⚠️" not in text
    assert text.count("almost nothing here.") == 2  # OpenAI's text is kept
    assert "(~0:00) w0 w1" in text  # the parts that came back whole are not touched
    assert transcribe.describe_flagged(records) is None
    filled = pipeline.spent[-1]["filled"]
    assert filled == {
        "model": "medium",
        "seconds": filled["seconds"],
        "parts": 2,
        "filled": 2,
        "added_words": 64,
        "failed": 0,
    }


def test_a_part_where_local_whisper_hears_nothing_more_keeps_its_mark(pipeline):
    whisper, loads = StretchWhisper(_HEARS_NOTHING_MORE), []

    text = pipeline.run(
        _tone(15 * MINUTE), FakeClient(_still_thin), fill=_loader(whisper, loads)
    )

    assert text.split("\n\n")[0] == (
        "🔍 Local Whisper (medium) checked the 2 part(s) that came back "
        "incomplete from OpenAI: 2 still marked ⚠️."
    )
    assert "🧩 (" not in text
    kept = "so speech here may be missing. Local Whisper (medium) heard 3 words here"
    assert text.count(kept) == 2
    records = pipeline.spent[-1]["chunks"]
    warning = transcribe.describe_flagged(records)
    assert warning.startswith("Speech may be missing in 2 part(s) — ")
    heard = "local Whisper (medium) heard 3 words there, nothing more"
    assert warning.count(heard) == 2
    assert pipeline.spent[-1]["filled"]["filled"] == 0


def _still_looping(name, ms):
    if name.startswith("chunk_001"):
        return _text(_looped(), tokens=600)
    return _text(_speech(600, start=1_000 * int(name[6:9])), tokens=800)


@pytest.mark.parametrize("answer", [_still_thin, _still_looping])
def test_only_the_parts_still_flagged_go_to_local_whisper(pipeline, answer):
    whisper = StretchWhisper(_HEARS_NOTHING_MORE)

    pipeline.run(_tone(15 * MINUTE), FakeClient(answer), fill=_loader(whisper, []))

    records = pipeline.spent[-1]["chunks"]
    flagged = [r for r in records if r["thin"] or r["looped"]]
    assert len(flagged) == 2
    assert whisper.lengths == [pytest.approx(r["end"] - r["start"]) for r in flagged]
    assert all("local_check" in r for r in flagged)
    assert not any("local_check" in r for r in records if r not in flagged)


def test_a_looped_part_is_filled_with_what_its_repeats_stand_in_for(pipeline):
    # The shape of the 2026-11-19 call: the part's speech, then one sentence over
    # and over where the rest should have been. Aligned with the repeats, the
    # lost speech would pass for another wording of them (found live with
    # `medium`, 2026-11-20: 195 words heard, none added).
    lost = f"{_LOST} {_speech(40, start=5_000)}"  # 72 words
    whisper = StretchWhisper([(0.0, 60.0, _speech(250)), (70.0, 90.0, lost)])

    text = pipeline.run(
        _tone(15 * MINUTE), FakeClient(_still_looping), fill=_loader(whisper, [])
    )

    looped = [r for r in pipeline.spent[-1]["chunks"] if r["looped"]]
    assert [r["local_check"]["added_words"] for r in looped] == [72, 72]
    for half in looped:
        assert f"🧩 ({_clock(half['start'] + 70)}) The board approved" in text
        assert f"🔍 ({_clock(half['start'])}–{_clock(half['end'])}) The model " in text
    assert "⚠️" not in text
    # OpenAI's answer is still written as it came, repeats and all.
    assert text.count("So whenever you change any data") == 20


def test_repeats_are_left_out_for_the_alignment_only_once_seen():
    assert transcribe.without_repeats(_looped(20, repeats=3)) == (
        " ".join(f"w{i}" for i in range(20))
        + " so whenever you change any data please tell me in the chat correct yes"
    )
    assert transcribe.without_repeats(_speech(30)) == " ".join(
        f"w{i}" for i in range(30)
    )


def test_a_run_with_nothing_left_incomplete_loads_no_local_model(pipeline):
    loads: list[str] = []

    text = pipeline.run(
        _tone(15 * MINUTE),
        FakeClient(_thin_answer),  # thin once, whole in halves
        fill=_loader(StretchWhisper(_HEARS_THE_LOSS), loads),
    )

    assert loads == []
    assert "filled" not in pipeline.spent[-1]
    assert "🔍" not in text


def test_a_local_model_that_cannot_load_leaves_the_marks_and_the_run(pipeline):
    def broken():
        raise RuntimeError("no space left for the model")

    text = pipeline.run(
        _tone(15 * MINUTE), FakeClient(_still_thin), fill=(broken, "medium")
    )

    assert text.count("so speech here may be missing.") == 2
    assert "🔍" not in text
    filled = pipeline.spent[-1]["filled"]
    assert filled["failed"] == 2 and filled["filled"] == 0
    assert filled["error"] == "no space left for the model"
    records = pipeline.spent[-1]["chunks"]
    assert records[2]["local_check"] == {
        "model": "medium",
        "error": "no space left for the model",
    }
    assert transcribe.describe_flagged(records).startswith("Speech may be missing in 2")


def test_the_whole_recording_check_marks_a_flagged_part_it_filled_as_filled(pipeline):
    # 20 words every 10 s for the two whole parts, then the halves of part 002:
    # the first is where the loss is, the second has only OpenAI's three words.
    said = [
        (10.0 * i, 10.0 * i + 10, " ".join(f"w{j}" for j in range(w, w + 20)))
        for i, w in enumerate([*range(0, 600, 20), *range(1_000, 1_600, 20)])
    ]
    said += [
        (601.0, 603.0, "almost nothing here."),
        (620.0, 635.0, _LOST),
        (880.0, 882.0, "almost nothing here."),
    ]
    whisper = FakeWhisper(
        [SimpleNamespace(start=s, end=e, text=t) for s, e, t in said], duration=900.0
    )

    text = pipeline.run(
        _tone(15 * MINUTE), FakeClient(_still_thin), verify=(whisper, "base")
    )

    first, second = pipeline.spent[-1]["chunks"][2:]
    assert first["local_check"] == {
        "model": "base",
        "local_words": 35,
        "added_words": 32,
    }
    assert second["local_check"] == {
        "model": "base",
        "local_words": 3,
        "added_words": 0,
    }
    # The filled half loses its "may be missing"; the other keeps it.
    assert f"🔍 ({_clock(first['start'])}–{_clock(first['end'])}) This part" in text
    assert f"⚠️ ({_clock(first['start'])}" not in text
    assert (
        f"⚠️ ({_clock(second['start'])}–{_clock(second['end'])}) This part came back "
        "with far fewer words than expected"
    ) in text
    assert "Local Whisper (base) heard 3 words here and found nothing more." in text
    warning = transcribe.describe_flagged(pipeline.spent[-1]["chunks"])
    assert warning.startswith("Speech may be missing in 1 part(s) — ")
    assert "parts" not in pipeline.spent[-1]["verified"]


def test_a_run_keeps_what_the_local_check_did_with_its_history_entry(
    pipeline, monkeypatch, tmp_path
):
    import json

    import db
    import runs

    audio = _tone(15 * MINUTE)
    monkeypatch.setattr(transcribe, "_load_audio", lambda path, folder: audio)
    monkeypatch.setattr(openai_api, "make_client", lambda key: FakeClient(_still_thin))
    db.init_db()
    request = runs.RunRequest(
        filename="meeting.wav",
        source_type="audio",
        audio_path=pipeline.source,
        transcript_path=tmp_path / "transcript_meeting.txt",
        srt_path=tmp_path / "transcript_meeting.srt",
        provider=config.PROVIDER_OPENAI,
        model=config.DEFAULT_MODEL,
        api_key="test-key",
        local_available=True,
    )
    results = SimpleNamespace()
    loaded = []

    def load(name):
        loaded.append(name)
        return StretchWhisper(_HEARS_THE_LOSS)

    runs.run(request, results, runs.RunHooks(load_local_model=load))

    assert loaded == [config.DEFAULT_LOCAL_FILL_MODEL]
    [row] = db.list_transcriptions()
    entry = db.get_transcription(row["id"])
    assert entry["transcript"].startswith("🔍 Local Whisper (medium) checked the 2")
    saved = json.loads(entry["usage_json"])["transcription"]
    assert saved["filled"]["added_words"] == 64
    assert [c.get("local_check", {}).get("added_words") for c in saved["chunks"]] == [
        None,
        None,
        32,
        32,
    ]
    [(level, note)] = results.notices
    assert level == "info"
    # Not ", in M:SS": the fake pass can take under a twentieth of a second,
    # which rounds to no time at all (as on the CI runner, 2026-11-20).
    assert note.startswith(
        "Local Whisper (medium) filled 2 of 2 part(s) that came back incomplete "
        "from OpenAI"
    )
    assert note.endswith("(32 words), marked 🧩.")


# --- what a thin part leaves behind, and silence that is not missing speech -------
#
# A real 78-minute meeting (2026-11-16): the first half of its first part came
# back with 8 words and was marked, yet 143 of its 150 seconds were silence;
# and the 11-word answer to a five-minute stretch of normal speech was
# replaced by its halves without its text being kept anywhere.


def _saved(name: str) -> dict:
    import json

    [path] = config.get_settings().temp_dir.rglob(f"{name}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _quiet(ms: int, db: float) -> AudioSegment:
    return _tone(ms).apply_gain(db + 3.0)  # the tone itself is at -3 dBFS


def test_silence_and_speech_are_measured_per_part():
    silence = AudioSegment.silent(duration=1000, frame_rate=16000)
    profile = transcribe.sound_profile(silence * 20 + _tone(10_000))
    assert profile == {
        "speech_seconds": 10.0,
        "silence_seconds": 20.0,
        "mean_dbfs": pytest.approx(-7.8, abs=0.1),
    }
    # Gaps shorter than a second are pauses between words, not silence.
    pauses = (_tone(2000) + silence[:500]) * 10
    assert transcribe.sound_profile(pauses)["silence_seconds"] == 0.0
    # A quiet recording's speech is speech, and its room noise is silence.
    quiet = _quiet(10_000, -45) + _quiet(5000, -75)
    assert transcribe.sound_profile(quiet)["speech_seconds"] == 10.0
    assert transcribe.sound_profile(quiet)["silence_seconds"] == 5.0
    # Digital silence has no mean volume worth a number.
    assert transcribe.sound_profile(silence * 5) == {
        "speech_seconds": 0.0,
        "silence_seconds": 5.0,
        "mean_dbfs": None,
    }


def test_an_answer_is_quoted_by_its_ends_in_the_log():
    assert transcribe._excerpt("short\nanswer") == '"short answer"'
    long = "a" * 120 + "b" * 50 + "c" * 120
    assert transcribe._excerpt(long) == f'"{"a" * 120}" … "{"c" * 120}"'


def test_a_mostly_silent_part_is_judged_by_its_speech_not_flagged(pipeline):
    # 50 s of speech in a five-minute part: 100 words is 120 a minute of
    # speech, though only 20 a minute of the part.
    silence = AudioSegment.silent(duration=250_000, frame_rate=16000)
    audio = _tone(10 * MINUTE) + _tone(50_000) + silence
    client = FakeClient(
        lambda name, ms: _text(_speech(100 if name == "chunk_002" else 600))
    )
    text = pipeline.run(audio, client)

    assert [name for name, _ in client.calls] == ["chunk_000", "chunk_001", "chunk_002"]
    assert "⚠️" not in text
    record = pipeline.spent[-1]["chunks"][2]
    assert record["speech_seconds"] == pytest.approx(50, abs=1)
    assert record["silence_seconds"] == pytest.approx(250, abs=1)
    assert record["words_per_min"] == pytest.approx(120, abs=3)
    assert not record["thin"]


def test_a_half_that_is_mostly_silence_is_not_marked(pipeline, caplog):
    # The real case: a thin part is split, and its first half is 143 s of
    # silence and 7 s of speech that came back as 8 words.
    silence = AudioSegment.silent(duration=143_000, frame_rate=16000)
    audio = _tone(10 * MINUTE) + silence + _tone(157_000)

    def answer(name, ms):
        words = {"chunk_002": 20, "chunk_002a": 8, "chunk_002b": 300}
        return _text(_speech(words.get(name, 600)))

    client = FakeClient(answer)
    with caplog.at_level("INFO", logger="transcribe"):
        text = pipeline.run(audio, client)

    assert [name for name, _ in client.calls][2:] == [
        "chunk_002",
        "chunk_002a",
        "chunk_002b",
    ]
    assert "⚠️" not in text
    records = pipeline.spent[-1]["chunks"]
    assert [r["part"] for r in records][2:] == ["002a", "002b"]
    assert records[2]["speech_seconds"] < 30 and not records[2]["thin"]
    assert transcribe.describe_flagged(records) is None
    assert "still thin" not in caplog.text


def test_a_thin_answer_split_in_halves_keeps_its_text_and_numbers(pipeline, caplog):
    thin = "the start of a long thin answer " + "x" * 300 + " and its very end"

    def answer(name, ms):
        if name == "chunk_002":
            result = _text(thin, tokens=5)
            result._request_id = "req_thin"
            return result
        return _thin_answer(name, ms)

    with caplog.at_level("INFO", logger="transcribe"):
        pipeline.run(_tone(15 * MINUTE), FakeClient(answer))

    [piece_a, _] = _saved("chunk_002")["pieces"]
    first = piece_a["first_answer"]
    assert first["reason"] == "thin" and first["text"] == thin
    assert first["record"]["request_id"] == "req_thin"
    assert first["record"]["output_tokens"] == 5
    assert first["record"]["speech_seconds"] == pytest.approx(300, abs=1)
    assert first["record"]["request"]["chunking_strategy"] is None
    # The split marker holds it too, so a resumed run still has it.
    assert _saved("part_002")["first_answer"] == first
    # The halves are what the transcript and the history row use; the row
    # keeps the replaced answer's figures, not its text.
    record = pipeline.spent[-1]["chunks"][2]
    assert "first_answer" not in record
    assert record["sent_again"] == {
        "reason": "thin",
        "words": 12,
        "words_per_min": first["record"]["words_per_min"],
    }
    [line] = [m for m in caplog.messages if m.startswith("Part 002 is thin")]
    assert '"the start of a long thin answer xxx' in line
    assert 'xxx and its very end"' in line and " … " in line


def test_a_first_part_judged_afterwards_keeps_its_first_answer(pipeline):
    pipeline.run(_tone(15 * MINUTE), FakeClient(_thin_start({"chunk_000"})))

    first = _saved("chunk_000")["pieces"][0]["first_answer"]
    assert first["text"] == "can you hear me now?"
    assert first["record"]["thin"] and first["record"]["typical_words_per_min"]


def test_every_part_records_how_it_was_requested(pipeline):
    client = FakeClient(_thin_answer)
    pipeline.run(_tone(15 * MINUTE), client)

    records = pipeline.spent[-1]["chunks"]
    assert all(
        r["request"]
        == {
            "model": "gpt-4o-transcribe",
            "response_format": "json",
            "language": None,
            "prompt": None,
            "chunking_strategy": None,
        }
        for r in records
    )
    # Off by default: nothing beyond the model and the file is sent.
    assert client.extras == [{}] * 5


def _auto_answers(client_ref: list, auto_words: int):
    """Thin at chunk_002 by default; ``auto_words`` words when sent with auto."""

    def answer(name, ms):
        if client_ref[0].extras[-1].get("extra_body") == {"chunking_strategy": "auto"}:
            return _text(_speech(auto_words), tokens=auto_words)
        return _thin_answer(name, ms)

    return answer


@pytest.fixture
def auto_chunking(monkeypatch):
    monkeypatch.setenv("THIN_RETRY_AUTO_CHUNKING", "true")
    config.get_settings.cache_clear()


def test_auto_chunking_that_brings_the_speech_back_replaces_the_split(
    pipeline, auto_chunking, caplog
):
    ref: list = []
    client = FakeClient(_auto_answers(ref, 600))
    ref.append(client)
    with caplog.at_level("INFO", logger="transcribe"):
        text = pipeline.run(_tone(15 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_001",
        "chunk_002",
        "chunk_002",
    ]
    assert client.extras[3] == {"extra_body": {"chunking_strategy": "auto"}}
    assert "almost nothing here" not in text and "⚠️" not in text
    [piece] = _saved("chunk_002")["pieces"]
    assert piece["record"]["request"]["chunking_strategy"] == "auto"
    assert piece["first_answer"]["text"] == "almost nothing here."
    assert pipeline.spent[-1]["requests"] == 4
    assert (
        "Part 002 sent again whole with chunking_strategy=auto: 3 → 600 words"
        in caplog.text
    )
    assert "no longer thin, kept" in caplog.text


def test_auto_chunking_that_stays_thin_is_split_as_usual(pipeline, auto_chunking):
    ref: list = []
    client = FakeClient(_auto_answers(ref, 3))
    ref.append(client)
    text = pipeline.run(_tone(15 * MINUTE), client)

    assert [name for name, _ in client.calls][2:] == [
        "chunk_002",
        "chunk_002",
        "chunk_002a",
        "chunk_002b",
    ]
    assert "⚠️" not in text
    first = _saved("chunk_002")["pieces"][0]["first_answer"]
    assert first["auto_chunking"]["record"]["request"]["chunking_strategy"] == "auto"
    assert pipeline.spent[-1]["requests"] == 6


def test_a_first_part_judged_afterwards_is_tried_with_auto_chunking_too(
    pipeline, auto_chunking
):
    ref: list = []
    thin_start = _thin_start({"chunk_000"})

    def answer(name, ms):
        if ref[0].extras[-1]:
            return _text(_speech(600), tokens=800)
        return thin_start(name, ms)

    client = FakeClient(answer)
    ref.append(client)
    text = pipeline.run(_tone(15 * MINUTE), client)

    assert [name for name, _ in client.calls] == [
        "chunk_000",
        "chunk_001",
        "chunk_002",
        "chunk_000",
    ]
    assert "can you hear me now?" not in text
    [piece] = _saved("chunk_000")["pieces"]
    assert piece["first_answer"]["text"] == "can you hear me now?"
    assert pipeline.spent[-1]["requests"] == 4


def test_auto_chunking_is_not_tried_with_a_model_that_lacks_it(pipeline, auto_chunking):
    client = FakeClient(_thin_answer)
    pipeline.run(_tone(30 * MINUTE), client, model="whisper-1")

    assert all(extra == {} for extra in client.extras)


def test_the_request_options_reach_openai_as_form_fields(tmp_path):
    # The real SDK against the fake server: what is logged is what is sent.
    import importlib.util
    import threading
    from http.server import ThreadingHTTPServer

    script = Path(__file__).parents[1] / "scripts" / "dev" / "fake_openai.py"
    spec = importlib.util.spec_from_file_location("fake_openai", script)
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)

    seen: list[dict[str, str]] = []
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), fake.make_handler(0, seen, text="a b c")
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = openai.OpenAI(
        api_key="test-key",
        base_url=f"http://127.0.0.1:{server.server_port}/v1",
        max_retries=0,
    )
    part = tmp_path / "chunk_000.mp3"
    part.write_bytes(b"not really audio")
    try:
        plain = transcribe._request(part, client, "gpt-4o-transcribe", False)
        auto = transcribe._request(
            part, client, "gpt-4o-transcribe", False, chunking_strategy="auto"
        )
    finally:
        server.shutdown()
        client.close()

    assert plain.text == auto.text == "a b c"
    assert seen == [
        {"model": "gpt-4o-transcribe"},
        {"model": "gpt-4o-transcribe", "chunking_strategy": "auto"},
    ]
