"""The whole page, headless: uploads, runs, failures and history (no network).

The engines are replaced with fakes that write a transcript, so these tests
exercise the UI flow — the two-step Start, run notices, result state and the
history fragment — not transcription itself.
"""

import json
import threading
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app
import audio
import config
import db
import transcribe
from exceptions import (
    IncompleteTranscriptionError,
    OpenAIAccountError,
    TranscriptionError,
)

_APP = """
import app
app.main()
"""
_TIMEOUT = 30


def _start(test: AppTest) -> AppTest:
    button = next(b for b in test.button if b.label == "Start Transcription")
    return button.click().run()


def _upload(test: AppTest, name: str, content: bytes) -> AppTest:
    return test.file_uploader[0].set_value((name, content, "audio/wav")).run()


def _clean_up(test: AppTest) -> AppTest:
    """Press "Clean temporary files" and answer its question with yes."""
    next(b for b in test.button if b.label == "Clean temporary files").click().run()
    return next(b for b in test.button if b.label == "Yes, clean up").click().run()


@pytest.fixture
def fake_openai(monkeypatch):
    """Replace the OpenAI pipeline; each call writes a transcript of the input."""
    calls = []

    def fake(input_file, output_file, api_key, **kwargs):
        calls.append(Path(input_file).read_bytes())
        callback = kwargs["progress_callback"]
        callback({"status": "progress", "message": "part 1 of 1", "progress": 0.0})
        Path(output_file).write_text(
            f"Transcript of {Path(input_file).read_bytes().decode()}", encoding="utf-8"
        )
        callback({"status": "complete", "message": "Transcription completed"})

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    return calls


def test_a_same_name_upload_with_new_content_is_the_file_transcribed(fake_openai):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "call.wav", b"first recording")
    _start(test)
    assert "first recording" in test.session_state.transcript_path.read_text(
        encoding="utf-8"
    )

    _upload(test, "call.wav", b"second recording")

    assert test.session_state.audio_path.read_bytes() == b"second recording"
    # The previous file's transcript must not be shown as this one's.
    assert test.session_state.transcript_path is None
    _start(test)
    assert fake_openai == [b"first recording", b"second recording"]


def test_two_runs_in_one_session_both_finish_and_are_saved(fake_openai):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")

    _start(test)
    _start(test)

    assert not test.exception
    assert len(db.list_transcriptions()) == 2
    assert test.session_state.job is None
    start = next(b for b in test.button if b.label == "Start Transcription")
    assert not start.disabled
    assert "progress_container" not in test.session_state
    assert any("Transcript of talk audio" in box.value for box in test.code)


_PROGRESS_SCRIPT = """
import streamlit as st
import app

if st.checkbox("More fields", key="more"):
    st.text_input("Extra field")
report = app.make_progress_callback(st.empty())
report({"status": "complete", "message": "Run finished"})
st.button("Below the progress box")
"""


def test_progress_is_drawn_in_this_run_s_placeholder():
    # A placeholder cached in session_state drew into a stale position from the
    # second run on: the message vanished, or replaced a widget after a layout
    # change. A per-run placeholder survives both.
    test = AppTest.from_string(_PROGRESS_SCRIPT).run()
    assert [s.value for s in test.success] == ["Run finished"]

    test.checkbox(key="more").check().run()

    assert [s.value for s in test.success] == ["Run finished"]
    assert len(test.text_input) == 1
    assert [b.label for b in test.button] == ["Below the progress box"]


_PARAMS = {
    "provider": config.PROVIDER_OPENAI,
    "model": config.DEFAULT_MODEL,
    "with_timestamps": False,
    "source_type": "audio",
    "visual": None,
}


def _start_button(test: AppTest):
    return next(b for b in test.button if b.label == "Start Transcription")


def test_an_interrupted_run_is_reported_and_the_controls_return(fake_openai):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    # What a stopped script leaves behind: a job whose worker thread has ended
    # without clearing it.
    worker = threading.Thread(target=lambda: None)
    worker.start()
    worker.join()
    test.session_state["job"] = {"params": _PARAMS, "worker": worker}
    test.run()

    assert test.session_state.job is None
    assert any("stopped before it finished" in w.value for w in test.warning)
    assert not _start_button(test).disabled
    assert fake_openai == []  # not silently restarted


def test_a_stopped_run_still_in_its_request_keeps_the_page_locked(fake_openai):
    # Stop only takes effect at the thread's next Streamlit call; until then it
    # may still be waiting for a paid request. Unlocking early let Start send
    # the same chunk again, in parallel.
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    earlier = test.session_state.audio_path.parent / "transcript_earlier.txt"
    earlier.write_text("An earlier result.", encoding="utf-8")
    test.session_state["transcript_path"] = earlier
    release = threading.Event()
    worker = threading.Thread(target=release.wait)
    worker.start()
    try:
        test.session_state["job"] = {"params": _PARAMS, "worker": worker}
        test.run()

        assert test.session_state.job is not None
        assert _start_button(test).disabled
        assert any("Stopping" in i.value for i in test.info)
        assert fake_openai == []  # the job is not started a second time
        # That run is already stopping; a Stop button would do nothing.
        assert not any(b.key == "stop_job" for b in test.button)
        # The result stays in sight and is no widget: editing one would stop a
        # job too, which is why it used to be locked along with the rest.
        assert [box.value for box in test.code] == ["An earlier result."]
    finally:
        release.set()
        worker.join()

    test.run()
    assert test.session_state.job is None
    assert not _start_button(test).disabled
    assert any("stopped before it finished" in w.value for w in test.warning)


def test_no_credit_is_one_clear_error_and_nothing_is_saved(monkeypatch):
    def refused(*args, **kwargs):
        raise OpenAIAccountError("OpenAI credit exhausted — add credit.")

    monkeypatch.setattr(transcribe, "transcribe_openai", refused)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    [error] = test.error
    assert error.value.startswith("OpenAI credit exhausted — add credit.")
    if app.LOCAL_AVAILABLE:
        assert "Local engine needs no key or credit" in error.value
    assert db.list_transcriptions() == []
    assert test.session_state.transcript_path is None


def test_a_partial_run_shows_what_it_has_but_does_not_save_it(monkeypatch):
    def stops_early(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("Part one.\n\n⚠️ Not transcribed", encoding="utf-8")
        raise IncompleteTranscriptionError("Cannot reach OpenAI.", completed=2, total=3)

    monkeypatch.setattr(transcribe, "transcribe_openai", stops_early)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    assert any("Partial transcript — 2 of 3" in w.value for w in test.warning)
    assert any("Stopped after part 2 of 3" in e.value for e in test.error)
    assert any("Part one." in box.value for box in test.code)
    assert db.list_transcriptions() == []
    assert test.session_state.elapsed_seconds is None


def test_history_entries_stay_closed_and_unloaded():
    db.init_db()
    for index in range(3):
        db.add_transcription(
            filename=f"meeting{index}.mkv",
            source_type="video",
            model="gpt-4o-transcribe",
            with_timestamps=False,
            transcript="long transcript " * 100,
        )
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    assert len(test.main.expander) == 3
    # Nothing inside a closed entry is built: no transcripts, no downloads.
    assert not test.code


def test_history_is_searched_and_sorted_by_date():
    """The owner, 2026-12-07: "a search here on History, and sorting by date
    ascending and descending"."""
    db.init_db()
    for name, said in (("plan.mkv", "the price list"), ("call.amr", "the release")):
        db.add_transcription(name, "audio", "whisper-1", False, said)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    def names():
        return [entry.label.split(" · ")[0] for entry in test.main.expander]

    assert names() == ["call.amr", "plan.mkv"]
    test.selectbox(key="hist_order").select(config.HISTORY_OLDEST_FIRST).run()
    assert names() == ["plan.mkv", "call.amr"]

    # A word from a transcript finds its entry; the count says of how many.
    test.text_input(key="hist_search").set_value("PRICE").run()
    assert names() == ["plan.mkv"]
    assert any("1 of 2 entries" in caption.value for caption in test.caption)
    # Nothing found is said by the count, and the search stays to be changed.
    test.text_input(key="hist_search").set_value("nothing like this").run()
    assert names() == []
    assert any("0 of 2 entries" in caption.value for caption in test.caption)
    assert test.text_input(key="hist_search").value == "nothing like this"


_VISUAL_RUN_SCRIPT = """
import streamlit as st
import app
import db

db.init_db()
app.init_session_state()
st.session_state.original_filename = "talk.mp4"
st.session_state.audio_path = st.session_state.audio
st.session_state.video_path = st.session_state.audio
app.run_transcription(
    st.session_state.provider, st.session_state.model, False, "video",
    visual={"model": "gpt-5.4-nano", "detail": "low", "interval": 30.0},
)
app.render_run_notices()
"""


def _fake_scan(image: Path, count: int, spacing: float = 10.0) -> dict:
    """A scan of `count` distinct screens (all scene changes), for the UI flow."""
    return {
        "duration": count * spacing,
        "width": 1920,
        "height": 1080,
        "frames": [
            {"time": i * spacing, "path": image, "scene": True, "hash": 0xFF << (8 * i)}
            for i in range(count)
        ],
    }


def _visual_run(tmp_path, monkeypatch, provider, model):
    """Run with on-screen context where OpenAI refuses the account."""
    import frames
    import vision

    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    ran = []

    def refused(*args, **kwargs):
        raise OpenAIAccountError("OpenAI credit exhausted — add credit.")

    def fake_local(input_file, output_file, whisper_model, **kwargs):
        ran.append("local")
        Path(output_file).write_text("Local transcript", encoding="utf-8")

    monkeypatch.setattr(frames, "scan_video", lambda *a, **k: _fake_scan(audio, 1))
    monkeypatch.setattr(vision, "describe_keyframes", refused)
    monkeypatch.setattr(
        transcribe, "transcribe_openai", lambda *a, **k: ran.append("x")
    )
    monkeypatch.setattr(transcribe, "transcribe_local", fake_local)
    monkeypatch.setattr(app, "load_whisper_model", lambda *a: object())
    monkeypatch.setattr(app, "_model_is_cached", lambda name: True)

    test = AppTest.from_string(_VISUAL_RUN_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["audio"] = audio
    test.session_state["provider"] = provider
    test.session_state["model"] = model
    return test.run(), ran


def test_no_credit_for_screenshots_stops_an_openai_run(tmp_path, monkeypatch):
    test, ran = _visual_run(tmp_path, monkeypatch, config.PROVIDER_OPENAI, "whisper-1")

    assert ran == []  # the transcription would be refused the same way
    [error] = test.error
    assert error.value.startswith("OpenAI credit exhausted — add credit.")


def test_no_credit_for_screenshots_only_warns_a_local_run(tmp_path, monkeypatch):
    test, ran = _visual_run(tmp_path, monkeypatch, config.PROVIDER_LOCAL, "base")

    assert ran == ["local"]
    assert any("On-screen context skipped" in w.value for w in test.warning)
    assert not test.error


def test_the_page_carries_the_script_that_counts_the_time_left_down():
    # The figure and the floor come from config, so the countdown in the
    # browser and the estimate from the pipeline cannot drift apart.
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    scripts = [e.proto for e in test.get("html") if "<script>" in e.proto.body]

    assert not test.exception
    assert len(scripts) == 1
    assert scripts[0].unsafe_allow_javascript
    assert f"/{config.REMAINING_PATTERN}/" in scripts[0].body
    assert f"const floor = {config.REMAINING_ROUND_SECONDS};" in scripts[0].body


def test_the_server_listens_on_localhost_only():
    # Transcripts are confidential and the app has no login: it must not be
    # reachable from the network unless someone deliberately says so.
    settings = tomllib.loads(
        (config.BASE_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    )
    assert settings["server"]["address"] in {"localhost", "127.0.0.1"}
    assert settings["browser"]["gatherUsageStats"] is False


def test_the_menu_with_the_theme_choice_is_kept():
    # "minimal" hides the whole menu at the top right, and with it the System /
    # Light / Dark theme choice; "viewer" drops only Deploy and the other
    # developer items.
    settings = tomllib.loads(
        (config.BASE_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    )
    assert settings["client"]["toolbarMode"] == "viewer"


_TWO_RUNS_SCRIPT = """
import streamlit as st
import app
import db

db.init_db()
app.init_session_state()
st.session_state.original_filename = "talk.wav"
st.session_state.audio_path = st.session_state.audio
if st.checkbox("More fields", key="more"):
    st.text_input("Extra field")
app.run_transcription("OpenAI API", "whisper-1", False, "audio")
st.button("Below the run")
"""


def test_each_run_draws_its_progress_in_a_fresh_placeholder(tmp_path, fake_openai):
    # The placeholder used to be kept in session_state; from the second run on
    # it pointed at a stale position, so the message vanished or replaced a
    # widget once the layout above it changed.
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"talk audio")
    test = AppTest.from_string(_TWO_RUNS_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["audio"] = audio
    test.run()
    assert [s.value for s in test.success] == ["Transcription completed"]

    test.checkbox(key="more").check().run()

    assert [s.value for s in test.success] == ["Transcription completed"]
    assert len(test.text_input) == 1
    assert [b.label for b in test.button] == ["Below the run"]
    assert len(db.list_transcriptions()) == 2


def test_cleaning_up_empties_the_uploader_instead_of_preparing_it_again():
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    uploads = config.get_settings().upload_dir
    assert (uploads / "talk.wav").exists()

    _clean_up(test)

    assert not (uploads / "talk.wav").exists()
    assert test.session_state.audio_path is None
    # A new uploader key is a new, empty uploader, so the next click cannot save
    # and extract the same file again. (AppTest cannot run past a key change
    # made by st.rerun, so the empty uploader itself is checked live.)
    assert test.session_state.uploader_generation == 1


def test_clean_up_is_refused_while_a_run_is_active_anywhere():
    import checkpoints

    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    uploads = config.get_settings().upload_dir
    with checkpoints.active_run():  # e.g. a run in another tab
        test.run()
        clean = next(b for b in test.button if "Clean temporary files" in b.label)
        assert clean.disabled
    assert (uploads / "talk.wav").exists()


_CLEAN_SCRIPT = """
import streamlit as st
import app
import checkpoints

app.init_session_state()
if st.session_state.get("hold"):
    with checkpoints.active_run():
        app.clean_temp_files()
else:
    app.clean_temp_files()
st.session_state.result = st.session_state.clean_message
"""


def test_clean_up_refuses_at_click_time_too(tmp_path):
    uploads = config.get_settings().upload_dir
    uploads.mkdir(parents=True, exist_ok=True)
    (uploads / "call.wav").write_bytes(b"x")
    test = AppTest.from_string(_CLEAN_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["hold"] = True
    test.run()

    assert test.session_state.result[0] == "warning"
    assert (uploads / "call.wav").exists()


def test_clean_up_is_refused_while_a_live_transcript_runs(monkeypatch):
    """Its lock and status are in temp/: the clean-up stopped halfway at them."""
    import live

    uploads = config.get_settings().upload_dir
    uploads.mkdir(parents=True, exist_ok=True)
    (uploads / "call.wav").write_bytes(b"x")
    monkeypatch.setattr(live, "is_running", lambda: True)

    test = AppTest.from_string(_CLEAN_SCRIPT, default_timeout=_TIMEOUT).run()

    assert test.session_state.result[0] == "warning"
    assert "live transcript is running" in test.session_state.result[1]
    assert (uploads / "call.wav").exists()


def test_clean_up_never_deletes_history_kept_inside_the_temp_folder(
    tmp_path, monkeypatch
):
    # DATA_DIR may point inside TEMP_DIR; the history must survive a clean-up.
    temp_dir = tmp_path / "work"
    monkeypatch.setenv("TEMP_DIR", str(temp_dir))
    monkeypatch.setenv("DATA_DIR", str(temp_dir / "history"))
    config.get_settings.cache_clear()
    db.init_db()
    (temp_dir / "segments-x").mkdir()
    (temp_dir / "transcript_call.txt").write_text("t", encoding="utf-8")

    test = AppTest.from_string(_CLEAN_SCRIPT, default_timeout=_TIMEOUT).run()

    assert test.session_state.result == ("success", "Temporary files cleaned.")
    assert (temp_dir / "history" / "transcriptions.db").exists()
    assert not (temp_dir / "segments-x").exists()
    assert not (temp_dir / "transcript_call.txt").exists()


def test_a_retry_that_fails_early_keeps_the_partial_banner(monkeypatch):
    calls = []

    def first_partial_then_refused(input_file, output_file, api_key, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            Path(output_file).write_text("Part one.", encoding="utf-8")
            raise IncompleteTranscriptionError("No connection.", completed=1, total=3)
        raise OpenAIAccountError("OpenAI credit exhausted — add credit.")

    monkeypatch.setattr(transcribe, "transcribe_openai", first_partial_then_refused)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)
    _start(test)

    # The partial text is still on screen, so it must still be marked partial.
    assert any("Partial transcript — 1 of 3" in w.value for w in test.warning)
    assert any("Part one." in box.value for box in test.code)


def test_notes_described_before_a_refusal_still_reach_a_local_transcript(
    tmp_path, monkeypatch
):
    import frames
    import vision

    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    received = []

    def refused_after_two(*args, collected=None, **kwargs):
        collected.extend(
            [
                {"time": 5.0, "description": "Title slide"},
                {"time": 40.0, "description": "Budget slide"},
            ]
        )
        raise OpenAIAccountError("OpenAI credit exhausted — add credit.")

    def fake_local(input_file, output_file, whisper_model, **kwargs):
        received.append(kwargs["visual_notes"])
        Path(output_file).write_text("Local transcript", encoding="utf-8")

    monkeypatch.setattr(frames, "scan_video", lambda *a, **k: _fake_scan(audio, 4))
    monkeypatch.setattr(vision, "describe_keyframes", refused_after_two)
    monkeypatch.setattr(transcribe, "transcribe_local", fake_local)
    monkeypatch.setattr(app, "load_whisper_model", lambda *a: object())
    monkeypatch.setattr(app, "_model_is_cached", lambda name: True)

    test = AppTest.from_string(_VISUAL_RUN_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["audio"] = audio
    test.session_state["provider"] = config.PROVIDER_LOCAL
    test.session_state["model"] = "base"
    test.run()

    assert [n["description"] for n in received[0]] == ["Title slide", "Budget slide"]
    assert any("incomplete" in w.value and "2 notes" in w.value for w in test.warning)


def test_the_cost_of_a_run_is_shown_and_saved(monkeypatch):
    import json

    def paid(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("Transcript.", encoding="utf-8")
        return {
            "requests": 2,
            "seconds": 600.0,
            "input_tokens": 12_000,
            "output_tokens": 3_000,
            "cost_usd": 0.06,
            "estimated": False,
        }

    monkeypatch.setattr(transcribe, "transcribe_openai", paid)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    assert any(
        ":material/payments: $0.06" in c.value and "12,000 → 3,000 tokens" in c.value
        for c in test.caption
    )
    [row] = db.list_transcriptions()
    assert row["cost_usd"] == 0.06
    saved = json.loads(db.get_transcription(row["id"])["usage_json"])
    assert saved["transcription"]["requests"] == 2


def test_a_partial_run_shows_what_it_has_spent_so_far(monkeypatch):
    def stops_early(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("Part one.", encoding="utf-8")
        spent = {
            "requests": 2,
            "seconds": 600.0,
            "input_tokens": 9_000,
            "output_tokens": 2_000,
            "cost_usd": 0.0425,
            "estimated": False,
        }
        raise IncompleteTranscriptionError(
            "No connection.", completed=2, total=3, spent=spent
        )

    monkeypatch.setattr(transcribe, "transcribe_openai", stops_early)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    assert any(
        ":material/payments: $0.04" in c.value
        and "spent so far, not saved to history" in c.value
        for c in test.caption
    )
    assert db.list_transcriptions() == []


def test_history_keeps_the_estimate_mark_and_says_local_runs_are_free():
    import json

    db.init_db()
    db.add_transcription(
        "a.wav",
        "audio",
        "gpt-4o-transcribe",
        False,
        "t",
        cost_usd=0.03,
        usage_json=json.dumps({"provider": config.PROVIDER_OPENAI, "estimated": True}),
    )
    db.add_transcription(
        "b.wav",
        "audio",
        "base",
        False,
        "t",
        cost_usd=0.0,
        usage_json=json.dumps({"provider": config.PROVIDER_LOCAL, "estimated": False}),
    )
    texts = {r["filename"]: app._history_cost(r) for r in db.list_transcriptions()}

    assert texts == {"a.wav": "≈ $0.03", "b.wav": "free (local)"}


_ESTIMATE_SCRIPT = """
import streamlit as st
import app

app.init_session_state()
st.session_state.video_path = st.session_state.video
visual = app.render_visual_options("video")
if visual and st.session_state.get("collect"):
    app.collect_visual_notes(visual, lambda info: None, [], stop_on_account_error=True)
"""


def test_the_run_never_describes_more_than_the_ceiling_shown(tmp_path, monkeypatch):
    import frames
    import vision

    video = tmp_path / "meeting.mkv"
    video.write_bytes(b"not decoded: the scan is faked")
    # Ten minutes: a distinct picture every 5 s for the first two, then a static
    # screen, plus two cuts later on.
    entries = [
        {
            "time": float(t),
            "path": video,
            "scene": t in (0, 300, 450),
            "hash": (t + 1) * 7919 if t < 120 or t in (300, 450) else 1,
        }
        for t in range(0, 600, 5)
    ]
    scan = {"duration": 600.0, "width": 1920, "height": 1080, "frames": entries}
    monkeypatch.setattr(frames, "scan_video", lambda *a, **k: scan)
    monkeypatch.setattr(app, "_video_length", lambda path, size: 600.0)
    described = []
    monkeypatch.setattr(
        vision,
        "describe_keyframes",
        lambda keyframes, *a, **k: described.append(len(keyframes)) or [],
    )

    test = AppTest.from_string(_ESTIMATE_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["video"] = video
    test.run()
    test.checkbox[0].set_value(True).run()
    test.slider[0].set_value(60).run()
    caption = next(c.value for c in test.caption if "At most" in c.value)
    shown = int(caption.split("**")[1])

    test.session_state["collect"] = True
    test.run()

    # Nothing is scanned before Start, so the caption gives the most a run can
    # describe (a look a minute, if each showed a new picture): 11, plus what
    # faster changes may add. The run describes the scan's own selection.
    assert shown == 11
    assert described == [len(frames.select_from_scan(scan, 60.0))]
    assert described[0] <= shown


def test_a_run_describes_a_screenshot_that_shares_a_picture_with_its_own(
    tmp_path, monkeypatch
):
    from PIL import Image, ImageDraw

    import frames
    import vision

    video = tmp_path / "deck.mkv"
    video.write_bytes(b"not decoded: the scan is faked")
    slide_one, slide_two = tmp_path / "frame_00001.jpg", tmp_path / "slide_two.jpg"
    for path, bars in ((slide_one, 2), (slide_two, 5)):
        image = Image.new("L", (160, 90), 0)
        for bar in range(bars):
            ImageDraw.Draw(image).rectangle((bar * 30, 0, bar * 30 + 12, 89), 255)
        image.save(path)
    scan = {
        "duration": 125.0,
        "width": 1920,
        "height": 1080,
        "frames": [
            {
                "time": 0.0,
                "path": slide_one,
                "scene": True,
                "hash": frames.dhash(slide_one),
                "shared": False,
            },
            # A different slide whose JPEG the scan shared with slide one.
            {
                "time": 120.0,
                "path": slide_one,
                "scene": True,
                "hash": frames.dhash(slide_two),
                "shared": True,
            },
        ],
    }
    monkeypatch.setattr(frames, "scan_video", lambda *a, **k: scan)
    extracted = []

    def extract(video_path, time, output):
        extracted.append(time)
        output.write_bytes(slide_two.read_bytes())
        return output

    monkeypatch.setattr(frames, "extract_frame", extract)
    sent = []

    def describe(keyframes, *args, picture=None, **kwargs):
        sent.extend(picture(frame).read_bytes() for frame in keyframes)
        return []

    monkeypatch.setattr(vision, "describe_keyframes", describe)

    test = AppTest.from_string(_ESTIMATE_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["video"] = video
    test.session_state["collect"] = True
    test.run()
    test.checkbox[0].set_value(True).run()

    assert not test.exception
    assert extracted == [120.0]
    assert sent == [slide_one.read_bytes(), slide_two.read_bytes()]


def test_when_the_cap_binds_the_caption_and_the_run_use_the_whole_limit(
    tmp_path, monkeypatch
):
    import frames
    import vision

    video = tmp_path / "busy.mkv"
    video.write_bytes(b"not decoded: the scan is faked")
    # 17 minutes of a different picture every 5 s.
    scan = {
        "duration": 1020.0,
        "width": 1920,
        "height": 1080,
        "frames": [
            {"time": float(t), "path": video, "scene": t == 0, "hash": (t + 1) * 7919}
            for t in range(0, 1020, 5)
        ],
    }
    monkeypatch.setattr(frames, "scan_video", lambda *a, **k: scan)
    monkeypatch.setattr(app, "_video_length", lambda path, size: 1020.0)
    described = []
    monkeypatch.setattr(
        vision,
        "describe_keyframes",
        lambda keyframes, *a, **k: described.append(len(keyframes)) or [],
    )

    test = AppTest.from_string(_ESTIMATE_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["video"] = video
    test.run()
    test.checkbox[0].set_value(True).run()
    test.slider[0].set_value(5).run()
    caption = next(c.value for c in test.caption if "At most" in c.value)

    test.session_state["collect"] = True
    test.run()

    assert "At most **200** screenshots" in caption
    assert "one every 5 s would give 205" in caption
    assert described == [200]


def test_start_uses_the_settings_on_the_page_not_those_of_the_run_before(monkeypatch):
    # Start clicked in the same moment as a change (or while the page was still
    # busy scanning) used to run with the previous run's settings.
    models = []

    def fake(input_file, output_file, api_key, **kwargs):
        models.append(kwargs["model"])
        Path(output_file).write_text("Said.", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")

    [model] = [s for s in test.selectbox if s.label == "Transcription model"]
    model.set_value("whisper-1")
    _start_button(test).click().run()

    assert models == ["whisper-1"]


def test_a_run_stopped_while_the_page_is_drawn_does_not_restart_later(
    fake_openai, monkeypatch
):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    original = app.render_history_tab

    def stopped(*args, **kwargs):
        raise RuntimeError("stands in for Stop, before the job started")

    # The Start click's run ends before it reaches the job.
    monkeypatch.setattr(app, "render_history_tab", stopped)
    _start_button(test).click().run()
    monkeypatch.setattr(app, "render_history_tab", original)
    test.run()

    assert fake_openai == []  # the stopped job is not run by the next rerun
    assert test.session_state.job is None
    assert any("stopped before it finished" in w.value for w in test.warning)
    assert not _start_button(test).disabled


def test_a_first_chunk_that_failed_after_paying_says_what_it_spent(monkeypatch):
    def fails(*args, **kwargs):
        error = TranscriptionError("Cannot reach OpenAI.")
        error.spent = {
            "requests": 2,
            "seconds": 450.0,
            "input_tokens": 2_000,
            "output_tokens": 2_148,
            "cost_usd": 0.026,
            "estimated": False,
        }
        raise error

    monkeypatch.setattr(transcribe, "transcribe_openai", fails)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    assert any("$0.03" in i.value and "spent so far" in i.value for i in test.info)


def _press_stop_now() -> None:
    """Press Stop from inside the running job, as a browser's click arrives.

    The click reaches the running script as a rerun request carrying the page's
    widget states plus the Stop button's trigger; Streamlit raises it at the
    script's next Streamlit call. (Streamlit 1.56 internals: AppTest cannot
    click while a run is in progress.)
    """
    from streamlit.proto.WidgetStates_pb2 import WidgetState, WidgetStates
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    from streamlit.runtime.scriptrunner_utils.script_requests import RerunData

    ctx = get_script_run_ctx()
    states = WidgetStates()
    # A browser sends a button press once: the Start click of this run must
    # not come back with it (it would request a new job and hide the bug of a
    # job that starts again after Stop).
    states.widgets.extend(
        state
        for state in ctx.session_state.get_widget_states()
        if state.WhichOneof("value") != "trigger_value"
    )
    stop_id = next(i for i in ctx.widget_ids_this_run if i.endswith("-stop_job"))
    states.widgets.append(WidgetState(id=stop_id, trigger_value=True))
    assert ctx.script_requests.request_rerun(RerunData(widget_states=states))


def test_stop_ends_the_run_after_the_part_in_progress(monkeypatch):
    parts = []

    def stopped_during_part_one(input_file, output_file, api_key, **kwargs):
        report = kwargs["progress_callback"]
        report({"status": "progress", "message": "Part 1 of 3…", "progress": 0.0})
        parts.append(1)
        _press_stop_now()  # while part 1 is with OpenAI
        # Part 1 is back (and saved); reporting part 2 is where the run stops.
        report({"status": "progress", "message": "Part 2 of 3…", "progress": 0.33})
        parts.append(2)
        raise AssertionError("the run went on after Stop")

    monkeypatch.setattr(transcribe, "transcribe_openai", stopped_during_part_one)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    assert not any(b.key == "stop_job" for b in test.button)  # only during a run

    _start(test)

    # AppTest reruns in the job's own thread (as Streamlit does with
    # runner.fastReruns off): the rerun must retire the job, not start it again.
    assert parts == [1]
    assert test.session_state.job is None
    assert not _start_button(test).disabled
    assert not any(b.key == "stop_job" for b in test.button)
    assert any("stopped before it finished" in w.value for w in test.warning)
    assert not any("Unexpected error" in e.value for e in test.error)
    assert db.list_transcriptions() == []


def test_a_stop_click_after_the_run_has_ended_changes_nothing():
    test = AppTest.from_string(
        "import streamlit as st\nimport app\napp.init_session_state()\n"
        "app._request_stop()\n"
        "st.session_state.flag = st.session_state.get('stop_requested')",
        default_timeout=_TIMEOUT,
    ).run()

    assert test.session_state.flag is None


_OWNED_JOB_SCRIPT = """
import threading
import streamlit as st
import app

if st.session_state.get("own_job"):
    st.session_state.job = {"params": None, "worker": threading.current_thread()}
    st.session_state.own_job = False
app.main()
"""


def test_stop_is_the_one_control_left_enabled_during_a_run(monkeypatch):
    monkeypatch.setattr(app, "_execute_job", lambda area, params: None)
    test = AppTest.from_string(_OWNED_JOB_SCRIPT, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")

    test.session_state["own_job"] = True
    test.run()

    assert _start_button(test).disabled
    stop = test.button(key="stop_job")
    assert not stop.disabled
    assert any("stops after the part in progress" in c.value for c in test.caption)


def test_a_stop_right_after_the_row_is_saved_leaves_no_saved_parts(monkeypatch):
    # Every Streamlit call, session state included, is where a Stop takes
    # effect. Between the history row and the discard of the saved parts,
    # a Stop would have let Start save the same transcript a second time.
    import checkpoints

    saved = []

    def fake(input_file, output_file, api_key, **kwargs):
        digest = checkpoints.file_digest(Path(input_file))
        parts = transcribe.checkpoint_dir(digest, kwargs["model"])
        parts.mkdir(parents=True, exist_ok=True)
        (parts / "chunk_000.json").write_text("{}", encoding="utf-8")
        saved.append(parts)
        Path(output_file).write_text("Transcript.", encoding="utf-8")

    real_add = db.add_transcription

    def add_then_stop(**row):
        row_id = real_add(**row)
        _press_stop_now()
        return row_id

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    monkeypatch.setattr(db, "add_transcription", add_then_stop)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")

    _start(test)

    [parts] = saved
    assert not parts.exists()
    assert len(db.list_transcriptions()) == 1
    assert test.session_state.job is None


def test_stop_with_fast_reruns_waits_for_the_part_in_progress(fake_openai):
    # Streamlit's default (runner.fastReruns): the click's rerun starts at once
    # in a new thread while the job's thread finishes the part it is in.
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    release = threading.Event()
    worker = threading.Thread(target=release.wait)
    worker.start()
    try:
        test.session_state["job"] = {"params": _PARAMS, "worker": worker}
        test.session_state["stop_requested"] = True  # what the callback set
        test.run()

        assert test.session_state.job is not None  # still locked
        assert _start_button(test).disabled
        assert any("Stopping" in i.value for i in test.info)
        assert "stop_requested" not in test.session_state
        assert fake_openai == []
    finally:
        release.set()
        worker.join()

    test.run()
    assert test.session_state.job is None
    assert any("stopped before it finished" in w.value for w in test.warning)


def test_a_stop_during_the_title_keeps_the_parts_for_the_next_start(monkeypatch):
    # The last step: the transcript is written but not saved. Its parts must
    # stay saved, so the next Start pays for nothing but the title.
    import checkpoints
    import titles

    runs = []

    def fake(input_file, output_file, api_key, **kwargs):
        digest = checkpoints.file_digest(Path(input_file))
        parts = transcribe.checkpoint_dir(digest, kwargs["model"])
        parts.mkdir(parents=True, exist_ok=True)
        (parts / "chunk_000.json").write_text("{}", encoding="utf-8")
        runs.append(parts)
        Path(output_file).write_text("Transcript.", encoding="utf-8")

    def title_then_stop(transcript, api_key, model):
        if len(runs) == 1:
            _press_stop_now()  # while the title request is with OpenAI
        return "A title", []

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    monkeypatch.setattr(titles, "make_title", title_then_stop)
    db.init_db()
    db.set_preference("title_mode", config.TITLE_MODE_APPEND)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")

    _start(test)

    assert db.list_transcriptions() == []
    assert runs[0].exists()  # kept for the next Start
    assert any("stopped before it finished" in w.value for w in test.warning)

    _start(test)

    [row] = db.list_transcriptions()
    assert row["title"] == "A title"
    assert not runs[0].exists()


def test_opening_the_page_clears_day_old_working_copies_once():
    import os
    import time

    uploads = config.get_settings().upload_dir
    uploads.mkdir(parents=True, exist_ok=True)
    then = time.time() - 48 * 3600
    old = uploads / "last week.mkv"
    old.write_bytes(b"video")
    os.utime(old, (then, then))

    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    assert not old.exists()
    later = uploads / "left meanwhile.mkv"
    later.write_bytes(b"video")
    os.utime(later, (then, then))
    test.run()
    assert later.exists()  # once per opened page, not on every click


def test_a_working_copy_deleted_meanwhile_is_prepared_again(fake_openai):
    # A page left open for days: its upload's copy was cleared as a day old.
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    saved = test.session_state.audio_path
    saved.unlink()

    test.run()

    assert saved.exists()
    _start(test)
    assert fake_openai == [b"talk audio"]
    assert len(db.list_transcriptions()) == 1


def test_an_uploaded_video_whose_copy_went_first_is_prepared_again(monkeypatch):
    # Found by review: an upload is saved a little before its WAV is extracted,
    # so a one-day cleanup can delete the video and keep the WAV.
    import audio

    extracted = []

    def fake_to_wav(source, output):
        extracted.append(Path(source).read_bytes())
        Path(output).write_bytes(b"wav")
        return Path(output)

    monkeypatch.setattr(audio, "to_wav", fake_to_wav)
    monkeypatch.setattr(app, "_make_preview", lambda source, stem: None)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "meeting.mkv", b"the video")
    video = test.session_state.video_path
    assert test.session_state.audio_path.exists()

    video.unlink()
    test.run()

    assert video.read_bytes() == b"the video"  # saved again from the upload
    assert extracted == [b"the video", b"the video"]


# --- what a run found out about its own answers ---------------------------------


def _flagged_summary() -> dict:
    return {
        "requests": 1,
        "seconds": 300.0,
        "input_tokens": 1_000,
        "output_tokens": 50,
        "cost_usd": 0.003,
        "estimated": False,
        "audio_seconds": 300.0,
        "chunks": [
            {
                "index": 0,
                "part": "000",
                "start": 0.0,
                "end": 300.0,
                "output_tokens": 50,
                "chars": 20,
                "words": 5,
                "words_per_min": 1.0,
                "request_id": "req_1",
                "thin": True,
                "capped": False,
                "typical_words_per_min": 120,
            }
        ],
    }


def test_a_run_with_a_thin_part_warns_and_history_repeats_it(monkeypatch):
    import json

    def flagged(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("Transcript.", encoding="utf-8")
        return _flagged_summary()

    monkeypatch.setattr(transcribe, "transcribe_openai", flagged)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    expected = "Speech may be missing in 1 part(s) — 0:00–5:00 (1 words/min against"
    assert any(expected in w.value for w in test.warning)
    [row] = db.list_transcriptions()
    saved = json.loads(db.get_transcription(row["id"])["usage_json"])
    assert saved["transcription"]["chunks"][0]["request_id"] == "req_1"

    # The entry says so too, for as long as the row lives.
    from streamlit.proto.WidgetStates_pb2 import WidgetState

    fresh = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    [entry] = fresh.main.expander
    states = fresh._tree.get_widget_states()
    states.widgets.append(WidgetState(id=entry.proto.id, bool_value=True))
    fresh._run(states)
    assert any(expected in w.value for w in fresh.warning)


def test_a_checked_run_says_what_the_local_pass_did(monkeypatch):
    def checked(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("Transcript.", encoding="utf-8")
        return {
            **_flagged_summary(),
            "chunks": [],
            "verified": {
                "model": "base",
                "seconds": 782.0,
                "paragraphs": 124,
                "anchored": 118,
                "gaps": 2,
                "added_words": 312,
            },
        }

    monkeypatch.setattr(transcribe, "transcribe_openai", checked)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    assert not test.warning
    assert any(
        i.value == "Checked against local Whisper (base) in 13:02: 118 of 124 "
        "paragraphs re-timed; 2 stretch(es) (312 words) the OpenAI answer lacked "
        "were added, marked 🧩."
        for i in test.info
    )
    assert any(
        "checked with local Whisper (base, free)" in c.value for c in test.caption
    )


def test_parts_local_whisper_filled_are_not_warned_about_and_history_says_so(
    monkeypatch,
):
    def filled(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("Transcript.", encoding="utf-8")
        summary = _flagged_summary()
        summary["chunks"][0]["local_check"] = {
            "model": "medium",
            "local_words": 330,
            "added_words": 312,
        }
        summary["filled"] = {
            "model": "medium",
            "seconds": 192.0,
            "parts": 1,
            "filled": 1,
            "added_words": 312,
            "failed": 0,
        }
        return summary

    monkeypatch.setattr(transcribe, "transcribe_openai", filled)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    note = (
        "Local Whisper (medium) filled 1 of 1 part(s) that came back incomplete "
        "from OpenAI, in 3:12: 0:00–5:00 (312 words), marked 🧩."
    )
    assert not test.warning
    assert [i.value for i in test.info] == [note]
    assert any(
        "1 incomplete part(s) checked with local Whisper (medium, free)" in c.value
        for c in test.caption
    )

    from streamlit.proto.WidgetStates_pb2 import WidgetState

    fresh = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    [entry] = fresh.main.expander
    states = fresh._tree.get_widget_states()
    states.widgets.append(WidgetState(id=entry.proto.id, bool_value=True))
    fresh._run(states)
    assert not fresh.warning
    assert any(c.value == f":material/fact_check: {note}" for c in fresh.caption)


def test_a_failed_check_is_a_warning_not_a_failed_run(monkeypatch):
    def unchecked(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("Transcript.", encoding="utf-8")
        return {
            **_flagged_summary(),
            "chunks": [],
            "verified": {"model": "base", "error": "model file corrupt"},
        }

    monkeypatch.setattr(transcribe, "transcribe_openai", unchecked)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    assert any(
        "check with local Whisper (base) failed: model file corrupt" in w.value
        for w in test.warning
    )
    assert len(db.list_transcriptions()) == 1


def test_the_parts_of_a_finished_run_are_kept_until_its_row_is_deleted(monkeypatch):
    import checkpoints

    def fake(input_file, output_file, api_key, **kwargs):
        digest = checkpoints.file_digest(Path(input_file))
        parts = transcribe.checkpoint_dir(digest, kwargs["model"])
        checkpoints.save(parts, "chunk_000", {"bounds": [0, 1000], "pieces": []})
        Path(output_file).write_text("Transcript.", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    _start(test)

    [row] = db.list_transcriptions()
    kept = checkpoints.kept_run_dir(row["id"])
    assert checkpoints.load(kept, "chunk_000") == {"bounds": [0, 1000], "pieces": []}
    # The run's own saved parts are gone, so Start would not reuse them.
    digest = checkpoints.file_digest(test.session_state.audio_path)
    assert transcribe.saved_chunk_count(digest, config.DEFAULT_MODEL) == 0

    app._delete_entry(row["id"])

    assert db.list_transcriptions() == []
    assert not kept.exists()


_ENGINE_SCRIPT = """
import streamlit as st
import app

provider, model = app.render_engine_options(False)
st.session_state.result = (
    provider, model, *app.render_output_options(provider, model, False)
)
"""


def test_the_check_is_offered_for_untimed_openai_runs_when_the_backend_is_there(
    monkeypatch,
):
    monkeypatch.setattr(app, "LOCAL_AVAILABLE", True)
    test = AppTest.from_string(_ENGINE_SCRIPT).run()

    verify = next(b for b in test.checkbox if b.label == "Verify with local Whisper")
    assert verify.value is False
    assert test.session_state.result[3] is None

    verify.set_value(True).run()

    [chooser] = [s for s in test.selectbox if s.key == "verify_model"]
    assert chooser.value == config.DEFAULT_VERIFY_MODEL
    assert test.session_state.result[3] == config.DEFAULT_VERIFY_MODEL


def _fill_caption(test: AppTest) -> list[str]:
    return [c.value for c in test.caption if "filled by local Whisper" in c.value]


def test_the_page_says_that_incomplete_parts_are_filled_locally(monkeypatch):
    monkeypatch.setattr(app, "LOCAL_AVAILABLE", True)
    test = AppTest.from_string(_ENGINE_SCRIPT).run()
    [caption] = _fill_caption(test)
    assert "filled by local Whisper (medium) — that part only" in caption

    # Not with the whole recording checked, nor with the setting off.
    verify = next(b for b in test.checkbox if b.label == "Verify with local Whisper")
    verify.set_value(True).run()
    assert not _fill_caption(test)
    monkeypatch.setenv("LOCAL_FILL", "false")
    config.get_settings.cache_clear()
    assert not _fill_caption(AppTest.from_string(_ENGINE_SCRIPT).run())


def test_the_check_is_not_offered_without_the_backend_or_for_timed_models(
    monkeypatch,
):
    monkeypatch.setattr(app, "LOCAL_AVAILABLE", False)
    test = AppTest.from_string(_ENGINE_SCRIPT).run()
    assert not [b for b in test.checkbox if b.label == "Verify with local Whisper"]

    monkeypatch.setattr(app, "LOCAL_AVAILABLE", True)
    test = AppTest.from_string(_ENGINE_SCRIPT).run()
    test.selectbox[0].set_value("whisper-1").run()
    assert not [b for b in test.checkbox if b.label == "Verify with local Whisper"]
    assert test.session_state.result[3] is None


def test_a_ticked_check_reaches_the_pipeline_with_the_loaded_model(monkeypatch):
    seen = []

    def fake(input_file, output_file, api_key, **kwargs):
        seen.append(kwargs["verify"])
        Path(output_file).write_text("Transcript.", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    monkeypatch.setattr(app, "LOCAL_AVAILABLE", True)
    monkeypatch.setattr(app, "_load_local_model", lambda name: f"model:{name}")
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    verify = next(b for b in test.checkbox if b.label == "Verify with local Whisper")
    verify.set_value(True).run()

    _start(test)

    assert seen == [
        (f"model:{config.DEFAULT_VERIFY_MODEL}", config.DEFAULT_VERIFY_MODEL)
    ]


def _copy_as_wav(source: Path, target: Path, **_: object) -> Path:
    """Stands in for audio.to_wav: the "extracted" audio is a copy, no ffmpeg."""
    target = Path(target)
    target.write_bytes(Path(source).read_bytes())
    return target


def test_the_screen_option_comes_before_the_subtitle_option(monkeypatch):
    monkeypatch.setattr(audio, "to_wav", _copy_as_wav)
    monkeypatch.setattr(app, "_make_preview", lambda source, stem: source)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    test.file_uploader[0].set_value(("talk.mp4", b"talk video", "video/mp4")).run()
    model = next(s for s in test.selectbox if s.label == "Transcription model")
    model.set_value("whisper-1").run()

    labels = [box.label for box in test.checkbox]
    screen = next(i for i, label in enumerate(labels) if "on screen" in label)
    subtitles = labels.index("Include timestamps & generate subtitles (.srt)")
    assert screen < subtitles


_BATCHED = "Faster local Whisper (batched, about 1.5×)"


def _batched_box(test: AppTest) -> list:
    return [box for box in test.checkbox if box.label == _BATCHED]


def test_batched_decoding_is_offered_only_when_a_local_pass_runs(monkeypatch):
    monkeypatch.setattr(app, "LOCAL_AVAILABLE", True)
    test = AppTest.from_string(_ENGINE_SCRIPT).run()
    # gpt-4o-transcribe without the check: nothing runs locally.
    assert not _batched_box(test)
    assert test.session_state.result[4] is False

    verify = next(b for b in test.checkbox if b.label == "Verify with local Whisper")
    verify.set_value(True).run()
    [box] = _batched_box(test)
    assert box.value is False  # off unless ticked
    box.set_value(True).run()
    assert test.session_state.result[4] is True

    test.radio[0].set_value(config.PROVIDER_LOCAL).run()
    assert _batched_box(test)

    test.radio[0].set_value(config.PROVIDER_OPENAI).run()
    test.selectbox[0].set_value("whisper-1").run()
    assert not _batched_box(test)
    assert test.session_state.result[4] is False


def test_a_ticked_batched_box_reaches_the_local_run_and_its_history_row(
    monkeypatch,
):
    seen = []

    def fake_local(input_file, output_file, whisper_model, **kwargs):
        seen.append(kwargs["batched"])
        Path(output_file).write_text("Local transcript.", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_local", fake_local)
    monkeypatch.setattr(app, "LOCAL_AVAILABLE", True)
    monkeypatch.setattr(app, "_load_local_model", lambda name: f"model:{name}")
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    engine = next(r for r in test.radio if r.label == "Engine")
    engine.set_value(config.PROVIDER_LOCAL).run()
    _batched_box(test)[0].set_value(True).run()

    _start(test)

    assert seen == [True]
    [row] = db.list_transcriptions()
    assert json.loads(row["usage_json"])["local_batched"] is True


def test_a_ticked_batched_box_reaches_the_cross_check(monkeypatch):
    seen = []

    def fake(input_file, output_file, api_key, **kwargs):
        seen.append((kwargs["verify"], kwargs["verify_batched"]))
        Path(output_file).write_text("Transcript.", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    monkeypatch.setattr(app, "LOCAL_AVAILABLE", True)
    monkeypatch.setattr(app, "_load_local_model", lambda name: f"model:{name}")
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    verify = next(b for b in test.checkbox if b.label == "Verify with local Whisper")
    verify.set_value(True).run()
    _batched_box(test)[0].set_value(True).run()

    _start(test)

    model = config.DEFAULT_VERIFY_MODEL
    assert seen == [((f"model:{model}", model), True)]
    [row] = db.list_transcriptions()
    assert json.loads(row["usage_json"])["local_batched"] is True


def _upload_several(test: AppTest, *files: tuple[str, bytes]) -> AppTest:
    return (
        test.file_uploader[0]
        .set_value([(name, content, "audio/wav") for name, content in files])
        .run()
    )


def _queue_lines(test: AppTest) -> list[str]:
    """The list under the uploader that says where each upload stands."""
    marks = (":material/schedule:", ":material/check_circle:")
    for block in test.markdown:
        if any(mark in block.value for mark in marks):
            return block.value.splitlines()
    return []


def test_several_uploads_are_transcribed_one_after_another(fake_openai):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(
        test, ("a.wav", b"a audio"), ("b.wav", b"b audio"), ("c.wav", b"c audio")
    )

    # The first is prepared and shown; the others wait their turn.
    assert test.session_state.original_filename == "a.wav"
    assert _queue_lines(test) == [
        "- :primary-badge[:material/play_arrow: next] a.wav",
        "- :gray-badge[:material/schedule: waiting] b.wav",
        "- :gray-badge[:material/schedule: waiting] c.wav",
    ]
    assert any("After this file: b.wav, c.wav" in c.value for c in test.caption)
    assert any("**0 / 3 done**" in m.value for m in test.markdown)
    assert any("**File 1 of 3.**" in c.value for c in test.caption)

    _start(test)

    # One Start, three runs in order, three rows — and the controls are back.
    assert fake_openai == [b"a audio", b"b audio", b"c audio"]
    assert sorted(r["filename"] for r in db.list_transcriptions()) == [
        "a.wav",
        "b.wav",
        "c.wav",
    ]
    assert test.session_state.job is None
    assert not _start_button(test).disabled
    assert _queue_lines(test) == [
        "- :green-badge[:material/check_circle: done] a.wav",
        "- :green-badge[:material/check_circle: done] b.wav",
        "- :green-badge[:material/check_circle: done] c.wav",
    ]
    assert any(
        "Transcribed before this file, one after another: a.wav, b.wav" in i.value
        for i in test.info
    )
    # The page shows the last file and its result.
    assert test.session_state.original_filename == "c.wav"
    transcript = Path(test.session_state.transcript_path).read_text(encoding="utf-8")
    assert transcript == "Transcript of c audio"


def test_a_file_that_fails_stops_the_queue_and_start_goes_on_from_it(monkeypatch):
    calls = []
    failing = {b"b audio"}

    def fake(input_file, output_file, api_key, **kwargs):
        content = Path(input_file).read_bytes()
        calls.append(content)
        if content in failing:
            raise TranscriptionError("rate limited")
        Path(output_file).write_text(
            f"Transcript of {content.decode()}", encoding="utf-8"
        )

    monkeypatch.setattr(transcribe, "transcribe_openai", fake)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(
        test, ("a.wav", b"a audio"), ("b.wav", b"b audio"), ("c.wav", b"c audio")
    )
    _start(test)

    # Stopped at b: its error is shown, a is saved, c was never sent.
    assert calls == [b"a audio", b"b audio"]
    assert [r["filename"] for r in db.list_transcriptions()] == ["a.wav"]
    assert any("rate limited" in e.value for e in test.error)
    assert any(
        "Transcribed before this file, one after another: a.wav" in i.value
        for i in test.info
    )
    assert any("Still waiting: c.wav" in i.value for i in test.info)
    assert _queue_lines(test) == [
        "- :green-badge[:material/check_circle: done] a.wav",
        "- :primary-badge[:material/play_arrow: next] b.wav",
        "- :gray-badge[:material/schedule: waiting] c.wav",
    ]
    assert test.session_state.job is None

    failing.clear()
    _start(test)

    assert calls == [b"a audio", b"b audio", b"b audio", b"c audio"]
    assert sorted(r["filename"] for r in db.list_transcriptions()) == [
        "a.wav",
        "b.wav",
        "c.wav",
    ]


def test_uploads_named_alike_keep_a_copy_each(fake_openai):
    """A recorder that reuses names: the second overwrote the first's copy."""
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(test, ("call.wav", b"first"), ("call.wav", b"second"))
    _start(test)

    assert fake_openai == [b"first", b"second"]
    uploads = config.get_settings().upload_dir
    assert (uploads / "call.wav").read_bytes() == b"first"
    assert (uploads / "call (2).wav").read_bytes() == b"second"
    # History and the page keep the name the file was uploaded under; the row
    # says which copy it was made from.
    rows = [db.get_transcription(r["id"]) for r in db.list_transcriptions()]
    assert {(r["filename"], r["transcript"], r["audio_path"]) for r in rows} == {
        ("call.wav", "Transcript of first", str(uploads / "call.wav")),
        ("call.wav", "Transcript of second", str(uploads / "call (2).wav")),
    }
    assert test.session_state.original_filename == "call.wav"


def test_videos_named_alike_keep_an_extracted_wav_each(fake_openai, monkeypatch):
    monkeypatch.setattr(audio, "to_wav", _copy_as_wav)
    monkeypatch.setattr(audio, "to_preview", _copy_as_wav)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(test, ("meeting.mkv", b"first"), ("meeting.mkv", b"second"))
    _start(test)

    assert fake_openai == [b"first", b"second"]
    settings = config.get_settings()
    assert (settings.upload_dir / "meeting.mkv").read_bytes() == b"first"
    assert (settings.upload_dir / "meeting (2).mkv").read_bytes() == b"second"
    assert (settings.temp_dir / "meeting.wav").read_bytes() == b"first"
    assert (settings.temp_dir / "meeting (2).wav").read_bytes() == b"second"


def test_a_file_added_after_the_queue_finished_is_taken_next(fake_openai):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(test, ("a.wav", b"a audio"), ("b.wav", b"b audio"))
    _start(test)
    assert fake_openai == [b"a audio", b"b audio"]

    # The browser keeps the files already there (and their ids) and adds one.
    kept = [
        (f.file_id, f.name, f.getvalue(), f.type)
        for f in test.session_state["uploader_0"]
    ]
    test.file_uploader[0]._files = [*kept, ("id-c", "c.wav", b"c audio", "audio/wav")]
    test.run()

    assert test.session_state.original_filename == "c.wav"
    assert test.session_state.transcript_path is None
    assert _queue_lines(test) == [
        "- :green-badge[:material/check_circle: done] a.wav",
        "- :green-badge[:material/check_circle: done] b.wav",
        "- :primary-badge[:material/play_arrow: next] c.wav",
    ]

    _start(test)

    assert fake_openai == [b"a audio", b"b audio", b"c audio"]
    # A fresh Start, a fresh tally: nothing was transcribed before c this time.
    assert not any("Transcribed before" in i.value for i in test.info)


def test_a_stopped_queue_says_which_files_still_wait(fake_openai):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(test, ("a.wav", b"a audio"), ("b.wav", b"b audio"))
    worker = threading.Thread(target=lambda: None)
    worker.start()
    worker.join()
    test.session_state["job"] = {"params": _PARAMS, "worker": worker}
    test.run()

    assert any("stopped before it finished" in w.value for w in test.warning)
    assert any("Still waiting: b.wav" in i.value for i in test.info)
    assert fake_openai == []


def test_cleaning_up_forgets_the_queue(fake_openai):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(test, ("a.wav", b"a audio"), ("b.wav", b"b audio"))
    _start(test)
    assert test.session_state.queue_done

    _clean_up(test)

    assert test.session_state.queue_done is None
    assert test.session_state.queue_waiting is None


def test_cleaning_up_asks_once_and_cancel_keeps_the_files():
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload(test, "talk.wav", b"talk audio")
    uploads = config.get_settings().upload_dir

    next(b for b in test.button if b.label == "Clean temporary files").click().run()

    assert (uploads / "talk.wav").exists()  # only asked so far
    assert any("Delete all working files now?" in w.value for w in test.warning)
    labels = [b.label for b in test.tabs[-1].button]
    # Cancel first, where the button was: a double click lands on it.
    assert labels == ["Cancel", "Yes, clean up"]

    next(b for b in test.button if b.label == "Cancel").click().run()

    assert (uploads / "talk.wav").exists()
    assert [b.label for b in test.tabs[-1].button] == ["Clean temporary files"]


def test_the_count_and_the_file_number_follow_the_queue(monkeypatch):
    def fails_on_b(input_file, output_file, api_key, **kwargs):
        if Path(input_file).read_bytes() == b"b audio":
            raise TranscriptionError("rate limited")
        Path(output_file).write_text("Transcript.", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_openai", fails_on_b)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    _upload_several(test, ("a.wav", b"a audio"), ("b.wav", b"b audio"))

    _start(test)  # a.wav is done, b.wav fails and stays on the page

    assert any("**1 / 2 done**" in m.value for m in test.markdown)
    assert any("**File 2 of 2.** The last one" in c.value for c in test.caption)
