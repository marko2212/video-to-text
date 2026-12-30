"""The command line: one JSON answer per command, the same run as the page."""

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import cli
import config
import db
import recordings
import runs
import transcribe
from exceptions import (
    IncompleteTranscriptionError,
    LiveError,
    TitleError,
    TranscriptionError,
)

_NAME = "2026-11-05 14-03-25 - daily - šema.wav"


def _call(capsys, *argv: str) -> tuple[int, dict]:
    code = cli.main(list(argv))
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture
def recording(tmp_path, monkeypatch) -> Path:
    """A two-minute recording in a Meeting folder (its length is not probed)."""
    folder = tmp_path / "Meeting"
    folder.mkdir()
    path = folder / _NAME
    path.write_bytes(b"daily audio")
    monkeypatch.setattr(recordings, "duration", lambda path: 120.0)
    return path


@pytest.fixture
def engine(monkeypatch) -> list[dict]:
    """Replace the OpenAI pipeline; each call writes a transcript of the input."""
    calls = []

    def fake(input_file, output_file, api_key, **kwargs):
        calls.append(kwargs)
        kwargs["progress_callback"]({"status": "progress", "message": "part 1 of 1"})
        text = f"Transcript of {Path(input_file).read_bytes().decode()}"
        Path(output_file).write_text(text, encoding="utf-8")
        if kwargs["srt_output_file"]:
            Path(kwargs["srt_output_file"]).write_text("1\n", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    return calls


def _work_folders() -> list[Path]:
    return list(config.get_settings().temp_dir.glob("cli-*"))


def test_transcribe_puts_the_text_beside_the_recording_and_into_history(
    capsys, recording, engine
):
    code, answer = _call(capsys, "transcribe", str(recording))

    target = recording.parent / "transcript_2026-11-05 14-03-25 - daily - šema.txt"
    assert code == cli.EXIT_DONE
    assert answer["status"] == "done"
    assert Path(answer["transcript"]) == target
    assert target.read_text(encoding="utf-8") == "Transcript of daily audio"
    assert answer["estimated_cost_usd"] == pytest.approx(0.012)
    assert (answer["engine"], answer["model"]) == ("openai", config.DEFAULT_MODEL)
    [row] = db.list_transcriptions()
    assert answer["row_id"] == row["id"]
    assert row["filename"] == _NAME
    assert _work_folders() == []


def test_progress_goes_to_standard_error_and_the_answer_is_one_object(
    capsys, recording, engine
):
    cli.main(["transcribe", str(recording)])

    captured = capsys.readouterr()
    assert "part 1 of 1" in captured.err
    assert json.loads(captured.out)["status"] == "done"


@pytest.mark.parametrize(
    ("installed", "argv", "fill"),
    [
        (True, [], config.DEFAULT_LOCAL_FILL_MODEL),
        (False, [], None),
        (True, ["--verify"], None),
    ],
)
def test_incomplete_parts_are_filled_locally_as_on_the_page(
    capsys, recording, engine, monkeypatch, installed, argv, fill
):
    monkeypatch.setattr(cli, "_local_installed", lambda: installed)
    monkeypatch.setattr(runs, "load_local_model", lambda name: f"model:{name}")

    code, _ = _call(capsys, "transcribe", str(recording), *argv)

    assert code == cli.EXIT_DONE
    offered = engine[-1]["fill"]
    assert (offered and offered[1]) == fill


def test_a_recording_with_a_transcript_is_left_alone(capsys, recording, engine):
    target = runs.sibling_transcript(recording)
    target.write_text("Corrected by hand.", encoding="utf-8")

    code, answer = _call(capsys, "transcribe", str(recording))

    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "exists")
    assert engine == []
    assert target.read_text(encoding="utf-8") == "Corrected by hand."

    code, answer = _call(capsys, "transcribe", str(recording), "--overwrite")

    assert (code, answer["status"]) == (cli.EXIT_DONE, "done")
    assert target.read_text(encoding="utf-8") == "Transcript of daily audio"


def test_a_run_over_the_limit_sends_nothing_until_it_is_confirmed(
    capsys, recording, engine, monkeypatch
):
    monkeypatch.setattr(recordings, "duration", lambda path: 3 * 3600.0)

    code, answer = _call(capsys, "transcribe", str(recording))

    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "needs_confirmation")
    assert answer["estimated_cost_usd"] == pytest.approx(1.08)
    assert answer["max_cost_usd"] == config.CLI_MAX_COST_USD
    assert engine == []
    assert db.list_transcriptions() == []

    code, answer = _call(capsys, "transcribe", str(recording), "--yes")

    assert (code, answer["status"]) == (cli.EXIT_DONE, "done")
    assert len(engine) == 1


def test_a_recording_of_unknown_length_needs_a_yes(
    capsys, recording, engine, monkeypatch
):
    monkeypatch.setattr(recordings, "duration", lambda path: None)

    code, answer = _call(capsys, "transcribe", str(recording))

    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "needs_confirmation")
    assert answer["estimated_cost_usd"] is None
    assert engine == []


def test_a_local_run_asks_for_no_key_and_no_confirmation(
    capsys, recording, monkeypatch
):
    def fake_local(input_file, output_file, model, **kwargs):
        Path(output_file).write_text(f"Local, {model}.", encoding="utf-8")

    monkeypatch.setattr(recordings, "duration", lambda path: 10 * 3600.0)
    monkeypatch.setattr(cli, "_local_installed", lambda: True)
    monkeypatch.setattr(runs, "load_local_model", lambda name: f"model:{name}")
    monkeypatch.setattr(transcribe, "transcribe_local", fake_local)
    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()

    code, answer = _call(
        capsys, "transcribe", str(recording), "--engine", "local", "--model", "small"
    )

    assert (code, answer["status"]) == (cli.EXIT_DONE, "done")
    assert answer["cost_usd"] == 0
    target = Path(answer["transcript"])
    assert target.read_text(encoding="utf-8") == "Local, model:small."


def test_a_run_that_stops_part_way_keeps_its_text_out_of_the_folder(
    capsys, recording, monkeypatch
):
    def stops(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("First part. ⚠️", encoding="utf-8")
        raise IncompleteTranscriptionError("no credit left.", completed=1, total=3)

    monkeypatch.setattr(transcribe, "transcribe_openai", stops)

    code, answer = _call(capsys, "transcribe", str(recording))

    assert (code, answer["status"]) == (cli.EXIT_PARTIAL, "partial")
    assert answer["parts"] == "1 of 3"
    assert (
        Path(answer["partial_transcript"])
        .read_text(encoding="utf-8")
        .startswith("First part.")
    )
    # Beside the recording a partial transcript would pass for a finished one.
    assert not runs.sibling_transcript(recording).exists()
    assert db.list_transcriptions() == []


def test_a_failed_run_says_why_in_json(capsys, recording, monkeypatch):
    def fails(*args, **kwargs):
        raise TranscriptionError("the file could not be read.")

    monkeypatch.setattr(transcribe, "transcribe_openai", fails)

    code, answer = _call(capsys, "transcribe", str(recording))

    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "the file could not be read." in answer["message"]
    assert _work_folders() == []
    assert not runs.sibling_transcript(recording).exists()


def test_subtitles_are_written_beside_the_transcript(capsys, recording, engine):
    code, answer = _call(
        capsys, "transcribe", str(recording), "--model", "whisper-1", "--srt"
    )

    assert code == cli.EXIT_DONE
    assert Path(answer["srt"]) == runs.sibling_transcript(recording).with_suffix(".srt")
    assert Path(answer["srt"]).exists()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--srt"], "whisper-1"),
        (["--model", "gpt-9"], "not a model of the openai engine"),
        (["--screens"], "--screens needs a video"),
        (["--from", "5:00"], "--from must be earlier"),
        (["--out-dir", "Z:/no/such/folder"], "There is no folder"),
    ],
)
def test_what_cannot_be_done_is_refused_before_anything_starts(
    capsys, recording, engine, argv, message
):
    code, answer = _call(capsys, "transcribe", str(recording), *argv)

    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert message in answer["message"]
    assert engine == []


def test_a_missing_file_and_a_missing_key_are_said_plainly(
    capsys, recording, engine, monkeypatch
):
    code, answer = _call(capsys, "transcribe", str(recording.parent / "gone.mkv"))
    assert code == cli.EXIT_FAILED
    assert "There is no file" in answer["message"]

    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()
    code, answer = _call(capsys, "transcribe", str(recording))
    assert code == cli.EXIT_FAILED
    assert "No OpenAI API key" in answer["message"]
    assert engine == []


def test_a_stretch_of_the_recording_is_priced_and_sent_as_a_span(
    capsys, recording, engine
):
    code, answer = _call(
        capsys, "transcribe", str(recording), "--from", "0:30", "--to", "1:30"
    )

    assert code == cli.EXIT_DONE
    assert answer["span"] == [30, 90]
    assert answer["estimated_cost_usd"] == pytest.approx(0.006)
    assert engine[0]["span"] == (30, 90)


def test_the_title_follows_the_setting_chosen_on_the_page(
    capsys, recording, engine, monkeypatch
):
    import titles

    monkeypatch.setattr(titles, "make_title", lambda *args: ("Daily", []))
    db.init_db()
    db.set_preference("title_mode", config.TITLE_MODE_APPEND)

    _, answer = _call(capsys, "transcribe", str(recording))
    assert answer["title"] == "Daily"

    _, answer = _call(capsys, "transcribe", str(recording), "--overwrite", "--no-title")
    assert answer["title"] is None


def test_estimate_starts_nothing_and_needs_no_key(
    capsys, recording, engine, monkeypatch
):
    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()

    code, answer = _call(capsys, "estimate", str(recording), "--engine", "openai")

    assert (code, answer["status"]) == (cli.EXIT_DONE, "estimate")
    assert answer["duration_seconds"] == 120.0
    assert answer["estimated_cost_usd"] == pytest.approx(0.012)
    assert answer["transcript"] is None
    assert engine == []
    assert _work_folders() == []


def test_latest_and_pending_list_a_folder_newest_first(capsys, recording):
    older = recording.parent / "phone_20261006-091106.amr"
    older.write_bytes(b"call")
    (recording.parent / "notes_2026-11-05.txt").write_text("notes", encoding="utf-8")
    runs.sibling_transcript(older).write_text("Call.", encoding="utf-8")

    code, answer = _call(capsys, "latest", str(recording.parent), "--count", "5")

    assert code == cli.EXIT_DONE
    listed = {Path(entry["recording"]).name: entry for entry in answer["recordings"]}
    assert set(listed) == {_NAME, older.name}
    assert listed[older.name]["transcript"].endswith(
        "transcript_phone_20261006-091106.txt"
    )
    assert listed[_NAME]["transcript"] is None
    assert listed[_NAME]["duration_seconds"] == 120.0

    code, answer = _call(capsys, "pending", str(recording.parent))

    assert [Path(entry["recording"]).name for entry in answer["recordings"]] == [_NAME]


def test_a_folder_that_is_not_there_is_an_answer_not_a_traceback(capsys, tmp_path):
    code, answer = _call(capsys, "pending", str(tmp_path / "nowhere"))

    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "There is no folder" in answer["message"]


def test_times_are_read_as_seconds_or_clock():
    assert cli._seconds("90") == 90
    assert cli._seconds("1:30") == 90
    assert cli._seconds("1:02:03") == 3723
    with pytest.raises(argparse.ArgumentTypeError):
        cli._seconds("half past")


def _row(row_id: int):
    return db.get_transcription(row_id)


def test_rename_gives_a_moved_recording_its_new_name_in_history(
    capsys, recording, engine, tmp_path
):
    bare = recording.with_name("2026-11-16 13-54-36.wav")
    recording.rename(bare)
    code, answer = _call(capsys, "transcribe", str(bare))
    row_id = answer["row_id"]
    before = _row(row_id)
    project = tmp_path / "Project" / "Meeting"
    project.mkdir(parents=True)
    moved = project / "2026-11-16 13-54-36 - daily - schema.wav"
    bare.rename(moved)

    code, answer = _call(capsys, "rename", str(bare), str(moved))

    assert code == cli.EXIT_DONE
    assert answer["status"] == "renamed"
    assert (answer["from"], answer["to"]) == (bare.name, moved.name)
    assert [entry["row_id"] for entry in answer["entries"]] == [row_id]
    after = _row(row_id)
    assert after["filename"] == moved.name
    # An audio file is transcribed where it lies: its stored path follows it.
    assert before["audio_path"] == str(bare)
    assert after["audio_path"] == str(moved)
    for column in ("transcript", "title", "cost_usd", "created_at", "usage_json"):
        assert after[column] == before[column]


def test_rename_by_name_keeps_a_video_rows_extracted_audio_path(capsys):
    db.init_db()
    row_id = db.add_transcription(
        filename="2026-11-16 11-01-49.mkv",
        source_type="video",
        model="gpt-4o-transcribe",
        with_timestamps=False,
        transcript="Text.",
        audio_path="C:/temp/cli-x/2026-11-16 11-01-49.wav",
    )

    code, answer = _call(
        capsys,
        "rename",
        "2026-11-16 11-01-49.mkv",
        "2026-11-16 11-01-49 - architecture - MPN.mkv",
    )

    assert (code, answer["status"]) == (cli.EXIT_DONE, "renamed")
    row = _row(row_id)
    assert row["filename"] == "2026-11-16 11-01-49 - architecture - MPN.mkv"
    assert row["audio_path"] == "C:/temp/cli-x/2026-11-16 11-01-49.wav"


def _add(name: str) -> int:
    db.init_db()
    return db.add_transcription(
        filename=name,
        source_type="video",
        model="gpt-4o-transcribe",
        with_timestamps=False,
        transcript=f"Text of {name}.",
    )


def test_every_run_of_the_recording_is_renamed_unless_one_row_is_named(capsys):
    first, second = _add("a.mkv"), _add("a.mkv")
    other = _add("b.mkv")

    code, answer = _call(capsys, "rename", "a.mkv", "a - one.mkv", "--id", str(first))

    assert code == cli.EXIT_DONE
    assert [entry["row_id"] for entry in answer["entries"]] == [first]
    assert [_row(i)["filename"] for i in (first, second, other)] == [
        "a - one.mkv",
        "a.mkv",
        "b.mkv",
    ]

    code, answer = _call(capsys, "rename", "a.mkv", "a - two.mkv")

    assert [entry["row_id"] for entry in answer["entries"]] == [second]
    assert _row(second)["filename"] == "a - two.mkv"

    code, answer = _call(capsys, "rename", "b.mkv", "b - x.mkv", "--id", str(first))

    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert f"no entry {first} named b.mkv" in answer["message"]
    assert _row(other)["filename"] == "b.mkv"


def test_a_dry_run_and_an_unknown_name_change_nothing(capsys):
    row_id = _add("a.mkv")

    code, answer = _call(capsys, "rename", "a.mkv", "a - one.mkv", "--dry-run")

    assert (code, answer["status"]) == (cli.EXIT_DONE, "dry_run")
    assert [entry["row_id"] for entry in answer["entries"]] == [row_id]
    assert _row(row_id)["filename"] == "a.mkv"

    code, answer = _call(capsys, "rename", "c.mkv", "c - one.mkv")

    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "not_found")
    assert answer["entries"] == []


@pytest.mark.parametrize(
    ("new", "reason"),
    [
        ("transcript_a - one.txt", "not a video or audio file name"),
        ("a.mkv", "are the same"),
        ("{missing}", "There is no file"),
    ],
)
def test_a_rename_that_looks_like_a_mistake_is_refused(capsys, tmp_path, new, reason):
    row_id = _add("a.mkv")
    new = new.replace("{missing}", str(tmp_path / "Meeting" / "a - one.mkv"))

    code, answer = _call(capsys, "rename", "a.mkv", new)

    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert reason in answer["message"]
    assert _row(row_id)["filename"] == "a.mkv"


def test_rename_gives_a_live_transcript_its_new_name(capsys, tmp_path):
    """It has no recording: its entry carries the name of its own text file."""
    import live

    old = "live 2026-12-06 09-00-00.txt"
    row_id = _add(old)
    moved = tmp_path / "Meeting" / "live 2026-12-06 09-00-00 - the budget.txt"
    moved.parent.mkdir()
    moved.write_text("(0:01) Me: We went over the budget.\n", encoding="utf-8")
    ended = {"state": "stopped", "transcript": str(tmp_path / "live" / old)}
    live._write_status(ended, sure=True)

    code, answer = _call(capsys, "rename", old, str(moved), "--dry-run")
    assert (code, answer["status"]) == (cli.EXIT_DONE, "dry_run")
    assert live.read_status() == ended

    code, answer = _call(capsys, "rename", old, str(moved))

    assert (code, answer["status"]) == (cli.EXIT_DONE, "renamed")
    assert (answer["from"], answer["to"]) == (old, moved.name)
    assert _row(row_id)["filename"] == moved.name
    # The Live tab still finds the last session's text, where it is now.
    assert live.read_status() == {**ended, "transcript": str(moved)}

    # By its name alone only History changes.
    code, answer = _call(capsys, "rename", moved.name, "live - once more.txt")
    assert (code, _row(row_id)["filename"]) == (cli.EXIT_DONE, "live - once more.txt")
    assert live.read_status()["transcript"] == str(moved)

    # It keeps a text file's name; a recording's entry never gets one.
    code, answer = _call(capsys, "rename", "live - once more.txt", "meeting.mkv")
    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "its new name ends in .txt too" in answer["message"]
    assert _row(row_id)["filename"] == "live - once more.txt"


def test_history_lists_entries_newest_first_and_filters_by_name(capsys):
    old = _add("2026-11-13 14-12-54.mkv")
    new = _add("2026-11-16 13-01-12.mkv")
    db.set_title(new, "API engine", None, None)

    code, answer = _call(capsys, "history")

    assert (code, answer["status"]) == (cli.EXIT_DONE, "listed")
    assert [entry["row_id"] for entry in answer["entries"]] == [new, old]
    assert answer["entries"][0]["recording"] == "2026-11-16 13-01-12.mkv"
    assert answer["entries"][0]["title"] == "API engine"
    assert "transcript" not in answer["entries"][0]

    code, answer = _call(capsys, "history", "--name", "2026-11-13")

    assert [entry["row_id"] for entry in answer["entries"]] == [old]

    code, answer = _call(capsys, "history", "--count", "1")

    assert [entry["row_id"] for entry in answer["entries"]] == [new]


# --- live: a transcript while people speak ----------------------------------


@pytest.fixture
def live_run(monkeypatch) -> list:
    """Replace the live session; each call is noted and answered as finished."""
    import live

    calls = []

    def fake(request, stop=None, on_paragraph=None):
        calls.append(request)
        if on_paragraph:
            on_paragraph("(0:01) Dobro veče.")
        return live.LiveResult(
            state=live.STATE_STOPPED,
            transcript=str(request.transcript),
            source=request.source,
            started_at="2026-12-04 23:30:00",
            seconds=62.0,
            seconds_sent=30.0,
            paragraphs=1,
            cost_usd=0.0085,
        )

    monkeypatch.setattr(live, "run", fake)
    return calls


def test_live_status_and_stop_when_nothing_runs(capsys):
    assert _call(capsys, "live", "--status") == (0, {"status": "idle", "session": None})

    code, answer = _call(capsys, "live", "--stop")

    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "not_running")


def test_live_listens_with_the_settings_and_reports_the_session(
    capsys, live_run, monkeypatch
):
    monkeypatch.setenv("LIVE_LANGUAGES", "sr, en")
    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan, Teams")
    monkeypatch.setenv("LIVE_PROMPT", "A client meeting.")
    config.get_settings.cache_clear()
    before = signal.getsignal(signal.SIGINT)

    code = cli.main(["live"])
    captured = capsys.readouterr()
    answer = json.loads(captured.out)

    (request,) = live_run
    assert code == 0
    assert request.api_key == "test-key"
    assert request.source == config.LIVE_SOURCE_CAPTURE
    assert request.languages == ("sr", "en")
    assert request.keywords == ("Smart Scan", "Teams")
    assert request.prompt == "A client meeting."
    assert request.delay == config.DEFAULT_LIVE_DELAY
    assert request.microphone
    assert request.max_minutes == config.LIVE_MAX_MINUTES
    assert request.transcript.parent == config.get_settings().live_dir
    assert answer == {
        "status": "stopped",
        "transcript": str(request.transcript),
        "source": config.LIVE_SOURCE_CAPTURE,
        "model": config.LIVE_MODEL,
        "languages": ["sr", "en"],
        "delay": config.DEFAULT_LIVE_DELAY,
        "who": True,
        "paragraph_pause": 1.0,
        "started_at": "2026-12-04 23:30:00",
        "seconds": 62.0,
        "seconds_sent": 30.0,
        "paragraphs": 1,
        "cost_usd": 0.0085,
        "cost_estimated": True,
        "row_id": None,
        "title": None,
        "notices": [],
        "message": None,
    }
    # The text is shown as it is written, on the stream for whoever watches.
    assert "(0:01) Dobro veče." in captured.err
    assert signal.getsignal(signal.SIGINT) is before


def test_live_options_replace_the_settings(capsys, live_run, tmp_path, recording):
    out = tmp_path / "meeting.txt"

    code, answer = _call(
        capsys,
        "live",
        "--from-file", str(recording),
        "--language", "mk",
        "--keyword", "Skopje",
        "--prompt", "",
        "--delay", "high",
        "--no-microphone",
        "--out", str(out),
        "--max-minutes", "5",
    )  # fmt: skip

    (request,) = live_run
    assert code == 0
    assert (request.source, request.recording) == (config.LIVE_SOURCE_FILE, recording)
    assert (request.languages, request.keywords) == (("mk",), ("Skopje",))
    assert (request.prompt, request.delay) == ("", "high")
    assert (request.microphone, request.max_minutes) == (False, 5.0)
    assert request.transcript == out
    assert answer["languages"] == ["mk"]


def test_live_can_be_told_to_leave_the_settings_out(capsys, live_run, monkeypatch):
    """The page's emptied fields: any language, no terms, whatever .env says."""
    monkeypatch.setenv("LIVE_LANGUAGES", "SR; en")
    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan")
    config.get_settings.cache_clear()

    cli.main(["live", "--any-language", "--no-keywords", "--quiet"])
    captured = capsys.readouterr()
    cli.main(["live", "--language=MK", "--keyword=-x"])

    silent, spoken = live_run
    assert (silent.languages, silent.keywords) == ((), ())
    # --quiet: the paragraphs are in the file, not repeated on standard error.
    assert "Dobro veče" not in captured.err
    assert (spoken.languages, spoken.keywords) == (("mk",), ("-x",))
    # And a setting typed with capitals and a semicolon is read, not refused.
    assert config.get_settings().live_languages == "sr,en"


def test_live_names_no_language_until_one_is_set(capsys, live_run, monkeypatch):
    """The app's own default is any language; whose meetings differ sets theirs."""
    code, answer = _call(capsys, "live")

    assert (code, answer["languages"]) == (0, [])
    assert live_run[0].who

    monkeypatch.setenv("LIVE_LANGUAGES", "sr, en, mk")
    monkeypatch.setenv("LIVE_WHO", "false")
    config.get_settings.cache_clear()
    _call(capsys, "live")

    assert (live_run[1].languages, live_run[1].who) == (("sr", "en", "mk"), False)

    # "any" in `.env` says the default in so many words; an empty line too.
    for line in ("Any", ""):
        monkeypatch.setenv("LIVE_LANGUAGES", line)
        config.get_settings.cache_clear()
        _call(capsys, "live")
        assert live_run[-1].languages == ()


@pytest.fixture
def live_said(monkeypatch) -> list:
    """Like ``live_run``, with a transcript left behind, so History gets a row."""
    import live

    calls = []

    def fake(request, stop=None, on_paragraph=None):
        calls.append(request)
        request.transcript.parent.mkdir(parents=True, exist_ok=True)
        request.transcript.write_text(
            "(0:01) Me: We went over the budget.\n", encoding="utf-8"
        )
        return live.LiveResult(
            state=live.STATE_STOPPED,
            transcript=str(request.transcript),
            source=request.source,
            started_at="2026-12-06 09:00:00",
            seconds=62.0,
            seconds_sent=30.0,
            paragraphs=1,
            cost_usd=0.0085,
        )

    monkeypatch.setattr(live, "run", fake)
    return calls


_TITLE_SPENT = {
    "kind": "title",
    "model": "gpt-5.4-mini",
    "input_tokens": 300,
    "output_tokens": 5,
    "cost_usd": 0.001,
    "estimated": False,
}


def test_a_live_transcript_is_named_when_it_ends_as_the_title_setting_says(
    capsys, live_said, monkeypatch, tmp_path
):
    import titles

    asked = []

    def name_it(transcript, api_key, model):
        asked.append((transcript, api_key, model))
        return "Budget review", [dict(_TITLE_SPENT)]

    monkeypatch.setattr(titles, "make_title", name_it)

    # Titles are off until they are switched on in Settings: nothing is asked.
    code, answer = _call(capsys, "live", "--out", str(tmp_path / "first.txt"))
    assert (code, answer["title"], answer["notices"], asked) == (0, None, [], [])
    assert db.get_transcription(answer["row_id"])["title"] is None

    db.set_preference("title_mode", config.TITLE_MODE_REPLACE)
    db.set_preference("title_model", "gpt-5.4-mini")
    code, answer = _call(capsys, "live", "--out", str(tmp_path / "second.txt"))

    assert (code, answer["status"], answer["title"]) == (0, "stopped", "Budget review")
    assert asked == [
        ("(0:01) Me: We went over the budget.\n", "test-key", "gpt-5.4-mini")
    ]
    row = db.get_transcription(answer["row_id"])
    assert row["title"] == "Budget review"
    # What the title cost is added to what the session cost.
    assert row["cost_usd"] == pytest.approx(0.0095)
    assert json.loads(row["usage_json"])["title"]["requests"] == 1

    # --no-title leaves one session unnamed, whatever Settings say.
    _, answer = _call(capsys, "live", "--no-title", "--out", str(tmp_path / "3.txt"))
    assert (answer["title"], len(asked)) == (None, 1)


def test_live_title_names_one_session_while_titles_are_off(
    capsys, live_said, monkeypatch, tmp_path
):
    import titles

    monkeypatch.setattr(titles, "make_title", lambda *args: ("Budget review", []))

    code, answer = _call(capsys, "live", "--title", "--out", str(tmp_path / "m.txt"))

    assert (code, answer["title"]) == (0, "Budget review")
    assert db.get_transcription(answer["row_id"])["title"] == "Budget review"

    # A title names the History entry: without one there is nothing to name.
    code, answer = _call(capsys, "live", "--title", "--no-history")
    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "--no-history makes none" in answer["message"]
    assert len(live_said) == 1


def test_a_title_that_cannot_be_made_leaves_the_session_as_it_ended(
    capsys, live_said, monkeypatch, tmp_path
):
    import titles

    def fail(*args):
        raise TitleError("OpenAI returned no title")

    monkeypatch.setattr(titles, "make_title", fail)
    db.init_db()
    db.set_preference("title_mode", config.TITLE_MODE_APPEND)

    code, answer = _call(capsys, "live", "--out", str(tmp_path / "m.txt"))

    assert (code, answer["status"], answer["title"]) == (0, "stopped", None)
    assert answer["notices"] == [
        {"level": "warning", "message": "No AI title: OpenAI returned no title"}
    ]
    assert db.get_transcription(answer["row_id"])["title"] is None


def test_a_session_in_which_nothing_was_said_asks_for_no_title(
    capsys, live_run, monkeypatch
):
    import titles

    asked = []
    monkeypatch.setattr(
        titles, "make_title", lambda *args: asked.append(args) or ("Empty", [])
    )
    db.init_db()
    db.set_preference("title_mode", config.TITLE_MODE_APPEND)

    _, answer = _call(capsys, "live")

    # No transcript, so no History entry, so nothing to name or to pay for.
    assert (answer["row_id"], answer["title"], asked) == (None, None, [])


def test_live_takes_what_settings_on_the_page_keep_and_options_replace_it(
    capsys, live_run, monkeypatch
):
    """Set once in Settings, it holds for a session started by a command too."""
    monkeypatch.setenv("LIVE_LANGUAGES", "de")
    monkeypatch.setenv("LIVE_DELAY", "minimal")
    config.get_settings.cache_clear()
    db.init_db()
    db.set_preference("live_languages", "mk, en")
    db.set_preference("live_delay", "high")
    db.set_preference("live_who", "off")

    _call(capsys, "live")
    _call(capsys, "live", "--language", "sr", "--delay", "low", "--who")
    _call(capsys, "live", "--any-language")

    kept, told, any_language = live_run
    assert (kept.languages, kept.delay, kept.who) == (("mk", "en"), "high", False)
    assert (told.languages, told.delay, told.who) == (("sr",), "low", True)
    assert any_language.languages == ()

    # "Any language", chosen on the page, is a choice too; --no-who over "on".
    db.set_preference("live_languages", "")
    db.set_preference("live_who", "on")
    _call(capsys, "live", "--no-who")

    assert (live_run[3].languages, live_run[3].who) == ((), False)


def test_live_takes_the_key_the_page_hands_over(capsys, live_run, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("LIVE_API_KEY", "typed-key")
    config.get_settings.cache_clear()

    code, _ = _call(capsys, "live")

    assert code == 0
    assert live_run[0].api_key == "typed-key"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--language", "xx"], "does not take the language xx"),
        (["--from-file", "nowhere.mkv"], "There is no file"),
        (["--language", "sr", "--any-language"], "not both"),
        (["--keyword", "x", "--no-keywords"], "not both"),
    ],
)
def test_live_refuses_what_it_cannot_do(capsys, live_run, argv, message):
    code, answer = _call(capsys, "live", *argv)

    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert message in answer["message"]
    assert live_run == []


def test_live_does_not_write_over_an_existing_file(capsys, live_run, tmp_path):
    out = tmp_path / "kept.txt"
    out.write_text("an earlier meeting", encoding="utf-8")

    code, answer = _call(capsys, "live", "--out", str(out))

    assert code == cli.EXIT_FAILED
    assert "already exists" in answer["message"]
    assert out.read_text("utf-8") == "an earlier meeting"


def test_live_needs_a_key(capsys, live_run, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()

    code, answer = _call(capsys, "live")

    assert code == cli.EXIT_FAILED
    assert "No OpenAI API key" in answer["message"]
    assert live_run == []


def test_live_is_not_started_twice(capsys, live_run, monkeypatch):
    import live

    monkeypatch.setattr(live, "is_running", lambda: True)

    code, answer = _call(capsys, "live")

    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "already_running")
    assert live_run == []


def test_a_failed_live_session_is_reported_with_its_text_so_far(
    capsys, monkeypatch, tmp_path
):
    import live

    def fake(request, stop=None, on_paragraph=None):
        return live.LiveResult(
            state=live.STATE_FAILED,
            transcript=str(request.transcript),
            source=request.source,
            started_at="2026-12-04 23:30:00",
            paragraphs=3,
            message="OpenAI credit exhausted",
        )

    monkeypatch.setattr(live, "run", fake)

    code, answer = _call(capsys, "live")

    assert code == cli.EXIT_FAILED
    assert (answer["status"], answer["paragraphs"]) == ("failed", 3)
    assert answer["message"] == "OpenAI credit exhausted"


def test_a_live_session_with_text_gets_a_history_entry(capsys, monkeypatch, tmp_path):
    import live

    def fake(request, stop=None, on_paragraph=None):
        request.transcript.parent.mkdir(parents=True, exist_ok=True)
        request.transcript.write_text("(0:01) Dobro veče.\n\n", encoding="utf-8")
        return live.LiveResult(
            state=live.STATE_STOPPED,
            transcript=str(request.transcript),
            source=request.source,
            started_at="2026-12-04 23:30:00",
            seconds=120.0,
            seconds_sent=60.0,
            paragraphs=1,
            cost_usd=0.017,
        )

    monkeypatch.setattr(live, "run", fake)
    out = tmp_path / "live 2026-12-04 23-30-00.txt"

    code, answer = _call(capsys, "live", "--out", str(out))

    row = db.get_transcription(answer["row_id"])
    assert code == 0
    assert row["filename"] == "live 2026-12-04 23-30-00.txt"
    assert (row["model"], row["provider"]) == (
        config.LIVE_MODEL,
        config.PROVIDER_OPENAI,
    )
    assert row["transcript"] == "(0:01) Dobro veče.\n\n"
    assert (row["elapsed_seconds"], row["duration_minutes"]) == (120.0, 2.0)
    assert row["cost_usd"] == 0.017
    saved = json.loads(row["usage_json"])
    assert saved["estimated"] and saved["provider"] == config.PROVIDER_OPENAI
    assert saved["transcription"]["seconds"] == 60.0
    # History reads the row like any other: an estimated cost, nothing flagged.
    assert runs.describe_cost(saved).count("1:00 of audio") == 1

    _, answer = _call(capsys, "live", "--no-history", "--out", str(tmp_path / "b.txt"))
    assert answer["row_id"] is None
    assert len(db.list_transcriptions()) == 1


def test_a_live_session_in_which_nothing_was_said_gets_no_history_entry(
    capsys, live_run
):
    _, answer = _call(capsys, "live")

    assert answer["row_id"] is None
    assert db.list_transcriptions() == []


# --- live: ending by itself, its window, started apart, waited for, checked ---


def test_live_ends_by_itself_after_the_quiet_minutes_chosen(
    capsys, live_run, monkeypatch
):
    _call(capsys, "live")
    monkeypatch.setenv("LIVE_QUIET_STOP_MINUTES", "30")
    config.get_settings.cache_clear()
    _call(capsys, "live")
    db.init_db()
    db.set_preference("live_quiet_stop", "0")
    _call(capsys, "live")
    _call(capsys, "live", "--stop-after-quiet", "2.5")

    # The app's own, `.env`, Settings on the page (never), the option.
    assert [request.quiet_stop_minutes for request in live_run] == [
        10.0,
        30.0,
        0.0,
        2.5,
    ]

    for wrong in ("-1", "nan"):
        code, answer = _call(capsys, "live", f"--stop-after-quiet={wrong}")
        assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
        assert "0 or more" in answer["message"]
    assert len(live_run) == 4


def test_live_shows_its_window_unless_told_not_to(capsys, live_run, live_windows):
    _call(capsys, "live")
    assert live_windows == [True]

    _call(capsys, "live", "--no-window")
    db.set_preference("live_window", "off")
    _call(capsys, "live")
    assert live_windows == [True]

    _call(capsys, "live", "--window")
    assert live_windows == [True, True]

    # Asking about a session, or for one that cannot start, opens none.
    _call(capsys, "live", "--status")
    _call(capsys, "live", "--stop")
    _call(capsys, "live", "--window", "--language", "xx")
    assert len(live_windows) == 2 and len(live_run) == 4


def test_live_check_says_what_the_devices_give_and_starts_nothing(
    capsys, live_run, live_windows, monkeypatch
):
    import live

    asked = []
    while_listening = []
    heard = {"seconds": 5.0, "speakers": {"heard": True}, "microphone": None}

    def check(microphone=True, on_progress=None):
        asked.append(microphone)
        on_progress({"left": 2.0, "levels": {"speakers": -30.0}})
        while_listening.append(live.read_check())
        return heard

    monkeypatch.setattr(live, "check_sound", check)
    # It sends nothing, so it needs no key.
    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()

    code, answer = _call(capsys, "live", "--check", "--no-microphone")

    assert code == 0
    assert answer == {"status": "checked", "session_running": False, **heard}
    assert asked == [False]
    assert live_run == [] and live_windows == []
    # How it stands while it listens, and then its answer, are also where the
    # page reads them: "Test the sound" shows the levels moving.
    assert while_listening == [{"left": 2.0, "levels": {"speakers": -30.0}}]
    assert live.read_check() == answer

    def no_device(microphone=True, on_progress=None):
        raise LiveError("Cannot listen to this computer's speakers: none.")

    monkeypatch.setattr(live, "check_sound", no_device)
    code, answer = _call(capsys, "live", "--check")
    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "Cannot listen" in answer["message"]
    assert live.read_check() == {"status": "failed", "message": answer["message"]}


def test_live_detach_starts_the_session_apart_and_returns(
    capsys, live_run, live_windows, monkeypatch, tmp_path, recording
):
    import live

    started = []
    session = {"state": "running", "transcript": "C:/data/live/live now.txt"}
    monkeypatch.setattr(
        live, "start_detached", lambda arguments: started.append(arguments)
    )
    monkeypatch.setattr(live, "read_status", lambda: session)

    code, answer = _call(capsys, "live", "--detach")

    assert (code, answer["status"], answer["session"]) == (0, "started", session)
    assert "live --wait" in answer["message"]
    assert started == [["--quiet", "--max-minutes=240"]]
    # The session and its window belong to the process that was started.
    assert live_run == [] and live_windows == []

    out = tmp_path / "meeting.txt"
    _call(
        capsys,
        "live", "--detach",
        "--language", "mk",
        "--keyword=-x",
        "--no-microphone", "--no-history", "--no-who", "--no-window",
        "--prompt", "",
        "--delay", "high",
        "--from-file", str(recording),
        "--out", str(out),
        "--max-minutes", "5",
        "--stop-after-quiet", "2.5",
    )  # fmt: skip
    assert started[1] == [
        "--quiet",
        "--language=mk",
        "--keyword=-x",
        "--no-microphone",
        "--no-history",
        "--prompt=",
        "--delay=high",
        "--no-who",
        "--no-window",
        f"--from-file={recording.resolve()}",
        f"--out={out.resolve()}",
        "--max-minutes=5",
        "--stop-after-quiet=2.5",
    ]

    # However it was shortened, it does not reach the process it starts.
    _call(capsys, "live", "--det", "--any-language", "--no-keywords", "--who")
    assert started[2] == [
        "--quiet",
        "--any-language",
        "--no-keywords",
        "--who",
        "--max-minutes=240",
    ]

    # The title is asked for by the session itself, at its end.
    _call(capsys, "live", "--detach", "--title")
    _call(capsys, "live", "--detach", "--no-title")
    assert [said[1] for said in started[3:]] == ["--title", "--no-title"]


def test_live_detach_says_what_stopped_the_start(capsys, live_run, monkeypatch):
    import live

    started = []

    def refuse(arguments):
        started.append(arguments)
        return "Cannot listen to this computer's speakers: none."

    monkeypatch.setattr(live, "start_detached", refuse)

    code, answer = _call(capsys, "live", "--detach")
    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "Cannot listen" in answer["message"]

    # What this terminal can refuse itself is refused before anything starts.
    code, answer = _call(capsys, "live", "--detach", "--language", "xx")
    assert (code, len(started)) == (cli.EXIT_FAILED, 1)
    assert "does not take the language xx" in answer["message"]

    monkeypatch.setattr(live, "is_running", lambda: True)
    code, answer = _call(capsys, "live", "--detach")
    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "already_running")
    assert len(started) == 1


_ENDED = {
    "state": "stopped",
    "transcript": "C:/data/live/live 2026-12-05 22-00-00.txt",
    "source": "capture",
    "model": config.LIVE_MODEL,
    "languages": ["sr", "en"],
    "delay": "low",
    "who": True,
    "paragraph_pause": 2.0,
    "started_at": "2026-12-05 22:00:00",
    "seconds": 3120.5,
    "seconds_sent": 1500.0,
    "paragraphs": 31,
    "cost_usd": 0.425,
    "message": "Stopped by itself: nothing was said for 10 minutes.",
}


def test_live_wait_passes_on_the_answer_of_a_session_started_apart(capsys, monkeypatch):
    import live

    said = {"status": "stopped", "started_at": "2026-12-05 22:00:00", "row_id": 7}
    waits = []
    monkeypatch.setattr(live, "wait_until_over", lambda: waits.append("waited"))
    monkeypatch.setattr(live, "read_status", lambda: _ENDED)
    monkeypatch.setattr(
        live, "read_answer", lambda wait=0.0: waits.append(wait) or said
    )

    assert _call(capsys, "live", "--wait") == (0, said)
    assert waits == ["waited", config.LIVE_ANSWER_WAIT_SECONDS]

    said["status"] = "failed"
    assert _call(capsys, "live", "--wait")[0] == cli.EXIT_FAILED


def test_live_wait_answers_from_the_status_when_the_session_left_no_answer(
    capsys, monkeypatch
):
    """One run in a terminal gave its answer there; one that was ended, nowhere."""
    import live

    monkeypatch.setattr(live, "read_status", lambda: _ENDED)
    db.init_db()
    row = db.add_transcription(
        filename="live 2026-12-05 22-00-00.txt",
        source_type="audio",
        model=config.LIVE_MODEL,
        with_timestamps=True,
        transcript="(0:01) Dobro veče.",
    )

    code, answer = _call(capsys, "live", "--wait")

    assert code == 0
    assert answer == {
        "status": "stopped",
        "transcript": _ENDED["transcript"],
        "source": "capture",
        "model": config.LIVE_MODEL,
        "languages": ["sr", "en"],
        "delay": "low",
        "who": True,
        "paragraph_pause": 2.0,
        "started_at": "2026-12-05 22:00:00",
        "seconds": 3120.5,
        "seconds_sent": 1500.0,
        "paragraphs": 31,
        "cost_usd": 0.425,
        "cost_estimated": True,
        "row_id": row,
        "title": None,
        "notices": [],
        "message": "Stopped by itself: nothing was said for 10 minutes.",
    }

    # A title the row has (the session asked for one) is said too.
    db.set_title(row, "Budget review", None, None)
    assert _call(capsys, "live", "--wait")[1]["title"] == "Budget review"

    # Its status still says "running" and nothing runs: nobody let it finish.
    killed = {**_ENDED, "state": "running", "message": "", "transcript": ""}
    monkeypatch.setattr(live, "read_status", lambda: killed)
    code, answer = _call(capsys, "live", "--wait")
    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "without saying how" in answer["message"]
    assert (answer["transcript"], answer["row_id"]) == (None, None)


def test_live_wait_and_stop_together_and_with_nothing_to_wait_for(capsys, monkeypatch):
    import live

    code, answer = _call(capsys, "live", "--wait")
    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "idle")
    code, answer = _call(capsys, "live", "--stop", "--wait")
    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "not_running")

    order = []
    monkeypatch.setattr(live, "request_stop", lambda: order.append("asked") or True)
    monkeypatch.setattr(live, "wait_until_over", lambda: order.append("waited"))
    monkeypatch.setattr(live, "read_status", lambda: _ENDED)

    code, answer = _call(capsys, "live", "--stop", "--wait")

    assert (code, answer["status"], order) == (0, "stopped", ["asked", "waited"])

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(live, "wait_until_over", interrupted)
    code, answer = _call(capsys, "live", "--wait")
    assert (code, answer["status"]) == (cli.EXIT_PARTIAL, "running")
    assert answer["session"] == _ENDED


@pytest.mark.parametrize(
    "argv",
    [
        ["--status", "--check"],
        ["--detach", "--wait"],
        ["--check", "--stop"],
        ["--status", "--stop", "--wait"],
        ["--pause", "--resume"],
        ["--mark", "--status"],
        ["--mark", "the price", "--pause"],
        ["--pause", "--stop"],
        ["--resume", "--wait"],
        ["--change-paragraph-pause", "2", "--pause"],
        ["--change-paragraph-pause", "2", "--stop"],
    ],
)
def test_live_does_one_thing_at_a_time(capsys, live_run, argv):
    code, answer = _call(capsys, "live", *argv)

    assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
    assert "Give one of --status, --check, --detach, --pause" in answer["message"]
    assert live_run == []


def test_live_pause_resume_and_mark_ask_the_running_session(
    capsys, live_run, monkeypatch
):
    import live

    asked = []
    session = {"state": "running", "paused": True}
    monkeypatch.setattr(live, "read_status", lambda: session)
    monkeypatch.setattr(live, "set_paused", lambda paused: asked.append(paused) or True)
    monkeypatch.setattr(live, "request_mark", lambda words: asked.append(words) or True)

    code, answer = _call(capsys, "live", "--pause")
    assert code == cli.EXIT_DONE
    assert answer == {"status": "paused", "session": session, "message": None}
    code, answer = _call(capsys, "live", "--resume")
    assert (code, answer["status"]) == (cli.EXIT_DONE, "resumed")
    code, answer = _call(capsys, "live", "--mark", "the price")
    assert (code, answer) == (cli.EXIT_DONE, {"status": "marked", "session": session})
    _call(capsys, "live", "--mark")
    assert asked == [True, False, "the price", ""]
    # None of them starts a session.
    assert live_run == []

    # The session did not say it had obeyed in the time it was given.
    monkeypatch.setattr(live, "set_paused", lambda paused: False)
    code, answer = _call(capsys, "live", "--pause")
    assert (code, answer["status"]) == (cli.EXIT_DONE, "paused")
    assert "has not said so yet" in answer["message"]

    monkeypatch.setattr(live, "set_paused", lambda paused: None)
    monkeypatch.setattr(live, "request_mark", lambda words: False)
    for option in ("--pause", "--resume", "--mark"):
        code, answer = _call(capsys, "live", option)
        assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "not_running")


def test_live_change_paragraph_pause_asks_the_running_session(
    capsys, live_run, monkeypatch
):
    import live

    asked = []
    session = {"state": "running", "paragraph_pause": 2.5}
    monkeypatch.setattr(live, "read_status", lambda: session)
    monkeypatch.setattr(
        live, "set_paragraph_pause", lambda seconds: asked.append(seconds) or True
    )

    code, answer = _call(capsys, "live", "--change-paragraph-pause", "2.5")

    assert code == cli.EXIT_DONE
    assert answer == {
        "status": "changed",
        "paragraph_pause": 2.5,
        "session": session,
        "message": None,
    }
    assert asked == [2.5]

    # The session did not say so in the time it was given.
    monkeypatch.setattr(live, "set_paragraph_pause", lambda seconds: False)
    code, answer = _call(capsys, "live", "--change-paragraph-pause", "2.5")
    assert (code, answer["status"]) == (cli.EXIT_DONE, "changed")
    assert "has not said so yet" in answer["message"]

    monkeypatch.setattr(live, "set_paragraph_pause", lambda seconds: None)
    code, answer = _call(capsys, "live", "--change-paragraph-pause", "2.5")
    assert (code, answer["status"]) == (cli.EXIT_NOT_STARTED, "not_running")

    # A pause the app does not take is refused here, before anything is asked.
    monkeypatch.setattr(
        live, "set_paragraph_pause", lambda seconds: asked.append(seconds) or True
    )
    for wrong in ("0", "0.2", "9", "nan"):
        code, answer = _call(capsys, "live", f"--change-paragraph-pause={wrong}")
        assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
        assert "--change-paragraph-pause takes seconds, 0.5 to 5" in answer["message"]
    assert asked == [2.5]
    # None of it starts a session.
    assert live_run == []


def test_live_reports_the_pause_a_session_ended_with(capsys, monkeypatch):
    """It can be changed while the session runs: the answer names the last one."""
    import live

    def changed_meanwhile(request, stop=None, on_paragraph=None):
        return live.LiveResult(
            state=live.STATE_STOPPED,
            transcript=str(request.transcript),
            source=request.source,
            started_at="2026-12-04 23:30:00",
            paragraph_pause=3.0,
        )

    monkeypatch.setattr(live, "run", changed_meanwhile)

    code, answer = _call(capsys, "live", "--paragraph-pause", "1.5", "--no-window")

    assert (code, answer["paragraph_pause"]) == (cli.EXIT_DONE, 3.0)


def test_live_takes_the_names_of_settings_then_env_unless_told_otherwise(
    capsys, live_run, monkeypatch
):
    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan")
    config.get_settings.cache_clear()
    db.init_db()
    _call(capsys, "live")
    # What the page's Settings box keeps comes before `.env`.
    db.set_preference("live_keywords", "Contoso, Teams")
    _call(capsys, "live")
    _call(capsys, "live", "--keyword", "Skopje")
    _call(capsys, "live", "--no-keywords")
    # Emptied on the page: none, without being told so here.
    db.set_preference("live_keywords", "")
    _call(capsys, "live")

    assert [request.keywords for request in live_run] == [
        ("Smart Scan",),
        ("Contoso", "Teams"),
        ("Skopje",),
        (),
        (),
    ]


def test_live_takes_the_pause_that_ends_a_paragraph_from_the_settings_or_the_option(
    capsys, live_run, monkeypatch
):
    import live

    _call(capsys, "live")
    monkeypatch.setenv("LIVE_PARAGRAPH_PAUSE", "2")
    config.get_settings.cache_clear()
    _call(capsys, "live")
    db.init_db()
    db.set_preference(live.PREFERENCE_PARAGRAPH_PAUSE, "3.5")
    _call(capsys, "live")
    code, answer = _call(capsys, "live", "--paragraph-pause", "0.5")

    # The app's own, `.env`, Settings on the page, the option.
    assert [request.paragraph_pause for request in live_run] == [1.0, 2.0, 3.5, 0.5]
    assert answer["paragraph_pause"] == 0.5

    for wrong in ("0", "0.2", "9", "nan"):
        code, answer = _call(capsys, "live", f"--paragraph-pause={wrong}")
        assert (code, answer["status"]) == (cli.EXIT_FAILED, "failed")
        assert "--paragraph-pause takes seconds, 0.5 to 5" in answer["message"]
    assert len(live_run) == 4

    # A session started apart is told the same.
    started = []
    monkeypatch.setattr(
        live, "start_detached", lambda arguments: started.append(arguments)
    )
    _call(capsys, "live", "--detach", "--paragraph-pause", "2.5")
    assert started == [["--quiet", "--max-minutes=240", "--paragraph-pause=2.5"]]


def test_a_live_session_does_not_load_what_only_a_recording_needs(tmp_path):
    # Whoever pressed Start waits while the session's process loads this
    # module: OpenAI's library alone was 1.7 of its 2.3 seconds (2026-12-29).
    # In a process of its own: here the other tests have loaded everything.
    code = (
        "import sys, cli; "
        "print([name for name in ('openai', 'transcribe', 'vision', 'pydub') "
        "if name in sys.modules])"
    )
    folders = {name: str(tmp_path) for name in ("DATA_DIR", "TEMP_DIR", "UPLOAD_DIR")}
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=config.BASE_DIR,
        env={**os.environ, **folders},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.stdout.strip() == "[]", done.stderr

    # What is left out is there as soon as a command uses it.
    assert cli.runs.source_type(Path("meeting.mkv")) == "video"
    assert callable(cli.titles.title_saved)
