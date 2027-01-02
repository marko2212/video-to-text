"""The AI title in the page: settings, runs, History and file names (no network)."""

import json
from pathlib import Path

import pytest
from streamlit.proto.WidgetStates_pb2 import WidgetState
from streamlit.testing.v1 import AppTest

import app
import config
import db
import titles
import transcribe
from exceptions import TitleError

_TIMEOUT = 30
_APP = """
import app
app.main()
"""
_RUN_SCRIPT = """
import streamlit as st
import app
import db

db.init_db()
app.init_session_state()
st.session_state.original_filename = "Meeting Recording.mp4"
st.session_state.audio_path = st.session_state.audio
app.run_transcription(st.session_state.provider, st.session_state.model, False, "audio")
app.render_run_notices()
app.render_results()
"""
_TITLE_RECORD = {
    "kind": "title",
    "model": "gpt-5.4-nano",
    "input_tokens": 3_000,
    "output_tokens": 5,
    "cost_usd": 0.001,
    "estimated": False,
}


def _prefer(mode: str) -> None:
    db.init_db()
    db.set_preference("title_mode", mode)


@pytest.fixture
def engines(monkeypatch):
    """Fake both engines; each writes a transcript. OpenAI reports its cost."""

    def fake_openai(input_file, output_file, api_key, **kwargs):
        Path(output_file).write_text("We went over the budget.", encoding="utf-8")
        return {
            "requests": 1,
            "seconds": 60.0,
            "input_tokens": 1_000,
            "output_tokens": 200,
            "cost_usd": 0.06,
            "estimated": False,
        }

    def fake_local(input_file, output_file, whisper_model, **kwargs):
        Path(output_file).write_text("Local talk about the budget.", encoding="utf-8")

    monkeypatch.setattr(transcribe, "transcribe_openai", fake_openai)
    monkeypatch.setattr(transcribe, "transcribe_local", fake_local)
    monkeypatch.setattr(app, "load_whisper_model", lambda *a: object())
    monkeypatch.setattr(app, "_model_is_cached", lambda name: True)


@pytest.fixture
def title_requests(monkeypatch):
    """Answer every title request with "Budget review"; list what was sent."""
    sent = []

    def fake(transcript, api_key, model):
        sent.append((transcript, model))
        return "Budget review", [dict(_TITLE_RECORD, model=model)]

    monkeypatch.setattr(titles, "make_title", fake)
    return sent


def _run(tmp_path, provider, model) -> AppTest:
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    test = AppTest.from_string(_RUN_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["audio"] = audio
    test.session_state["provider"] = provider
    test.session_state["model"] = model
    return test.run()


def test_an_openai_run_is_named_and_the_title_counted(
    tmp_path, engines, title_requests
):
    _prefer(config.TITLE_MODE_APPEND)

    test = _run(tmp_path, config.PROVIDER_OPENAI, "whisper-1")

    assert title_requests == [("We went over the budget.", config.DEFAULT_TITLE_MODEL)]
    [row] = db.list_transcriptions()
    assert row["title"] == "Budget review"
    assert row["filename"] == "Meeting Recording.mp4"
    assert row["cost_usd"] == pytest.approx(0.061)
    saved = json.loads(row["usage_json"])
    assert saved["title"]["input_tokens"] == 3_000
    assert any(
        ":material/label: AI title: Budget review" in c.value for c in test.caption
    )
    assert any("title 3,000 → 5 tokens" in c.value for c in test.caption)


def test_a_local_run_is_named_too(tmp_path, engines, title_requests):
    _prefer(config.TITLE_MODE_REPLACE)

    _run(tmp_path, config.PROVIDER_LOCAL, "base")

    assert title_requests[0][0] == "Local talk about the budget."
    [row] = db.list_transcriptions()
    assert row["title"] == "Budget review"
    assert row["cost_usd"] == pytest.approx(0.001)


def test_with_titles_off_nothing_is_sent(tmp_path, engines, title_requests):
    # Off is the default: no preference stored.
    _run(tmp_path, config.PROVIDER_OPENAI, "whisper-1")

    assert title_requests == []
    [row] = db.list_transcriptions()
    assert row["title"] is None
    assert json.loads(row["usage_json"])["title"] is None


def test_a_title_that_fails_only_warns_and_its_cost_still_counts(
    tmp_path, engines, monkeypatch
):
    def empty_answer(transcript, api_key, model):
        error = TitleError("OpenAI returned no title")
        error.usage_records = [_TITLE_RECORD]
        raise error

    monkeypatch.setattr(titles, "make_title", empty_answer)
    _prefer(config.TITLE_MODE_APPEND)

    test = _run(tmp_path, config.PROVIDER_OPENAI, "whisper-1")

    assert any("No AI title: OpenAI returned no title" in w.value for w in test.warning)
    assert not test.error
    [row] = db.list_transcriptions()
    assert row["title"] is None
    assert row["cost_usd"] == pytest.approx(0.061)


def test_without_a_key_a_local_run_is_saved_untitled(
    tmp_path, engines, title_requests, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    config.get_settings.cache_clear()
    _prefer(config.TITLE_MODE_APPEND)

    test = _run(tmp_path, config.PROVIDER_LOCAL, "base")

    assert title_requests == []
    assert any("needs an OpenAI API key" in i.value for i in test.info)
    [row] = db.list_transcriptions()
    assert row["title"] is None


def _settings(test: AppTest):
    """The Settings tab: the last one."""
    return test.tabs[-1]


def test_the_title_settings_are_kept_for_the_next_session():
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    mode = _settings(test).radio(key="title_mode")
    assert mode.value == config.TITLE_MODE_OFF
    # Nothing to choose while titles are off: the model is not drawn at all.
    assert "title_model" not in [box.key for box in test.selectbox]

    mode.set_value(config.TITLE_MODE_REPLACE).run()
    _settings(test).selectbox(key="title_model").set_value("gpt-5.4-mini").run()

    assert db.get_preferences() == {
        "title_mode": config.TITLE_MODE_REPLACE,
        "title_model": "gpt-5.4-mini",
    }
    later = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    assert later.radio(key="title_mode").value == config.TITLE_MODE_REPLACE
    assert later.selectbox(key="title_model").value == "gpt-5.4-mini"
    assert not later.selectbox(key="title_model").disabled

    # Switched off and on again in one session, the chosen model is still there.
    later.radio(key="title_mode").set_value(config.TITLE_MODE_OFF).run()
    assert "title_model" not in [box.key for box in later.selectbox]
    later.radio(key="title_mode").set_value(config.TITLE_MODE_APPEND).run()
    assert later.selectbox(key="title_model").value == "gpt-5.4-mini"
    assert not later.exception


def test_a_stored_model_no_longer_offered_falls_back_to_the_default():
    db.init_db()
    db.set_preference("title_mode", config.TITLE_MODE_APPEND)
    db.set_preference("title_model", "gpt-3-retired")

    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    assert test.selectbox(key="title_model").value == config.DEFAULT_TITLE_MODEL


def test_settings_say_the_key_is_loaded_in_one_small_line(monkeypatch):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    settings = _settings(test)
    assert "**:material/key: OpenAI API key**" in [m.value for m in settings.markdown]
    assert "Loaded from `.env`." in [line.value for line in settings.caption]
    # Not a box of its own, and no field to type a key into.
    assert not settings.success
    assert "openai_api_key_ui" not in [field.key for field in test.text_input]

    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    settings = _settings(test)
    assert "Loaded from `.env`." not in [line.value for line in settings.caption]
    assert settings.text_input(key="openai_api_key_ui") is not None


def test_settings_is_a_tab_with_everything_in_the_open_and_there_is_no_sidebar():
    """The owner, 2026-12-06: a tab of its own, with all the settings in it."""
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    settings = _settings(test)
    assert settings.label.endswith("Settings")
    assert not test.sidebar.children
    # Nothing is folded away, and nothing of it is drawn on another tab.
    assert not settings.expander
    keys = {"title_mode", "serbian_latin_box", "clean_temp"}
    drawn = [
        *settings.radio,
        *settings.checkbox,
        *settings.text_input,
        *settings.number_input,
        *settings.selectbox,
        *settings.button,
    ]
    assert keys <= {widget.key for widget in drawn}
    # The live transcript's are in the Live tab's own Settings box (the
    # owner, 2026-12-06 evening): one place each.
    assert not {key for key in (widget.key for widget in drawn) if "live" in key}
    assert not test.exception


def test_serbian_in_latin_script_is_a_switch_in_settings(monkeypatch):
    """It was in ``.env`` only, and a live transcript came out in two scripts."""
    monkeypatch.setenv("SERBIAN_LATIN", "false")
    config.get_settings.cache_clear()
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    box = _settings(test).checkbox(key="serbian_latin_box")
    assert not box.value
    assert db.get_preferences() == {}

    box.check().run()

    assert db.get_preferences() == {"serbian_latin": "on"}
    assert db.preference_on(config.PREFERENCE_SERBIAN_LATIN, False)
    # Another visit shows what was chosen, whatever `.env` says.
    later = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    assert _settings(later).checkbox(key="serbian_latin_box").value

    _settings(later).checkbox(key="serbian_latin_box").uncheck().run()

    assert db.get_preferences() == {"serbian_latin": "off"}
    assert not db.preference_on(config.PREFERENCE_SERBIAN_LATIN, True)


def test_the_browser_tab_carries_the_shortcuts_icon(monkeypatch):
    """One sign for the app, not an emoji on the tab and a picture on the desktop."""
    icons = []
    real = app.st.set_page_config

    def note(**options):
        icons.append(options["page_icon"])
        return real(**options)

    monkeypatch.setattr(app.st, "set_page_config", note)

    AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    assert icons == [str(config.APP_ICON_PATH)]
    assert config.APP_ICON_PATH.is_file()


def test_history_and_settings_are_the_last_tabs_and_live_stands_beside_transcribe(
    monkeypatch,
):
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    assert [tab.label.split(": ")[-1] for tab in test.tabs] == [
        "Transcribe",
        "Live",
        "History",
        "Settings",
    ]

    # Where the page may be opened from elsewhere, Live is not offered, and
    # neither are its settings.
    monkeypatch.setattr(app, "_local_files_allowed", lambda: False)
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()

    assert "live_languages" not in [field.key for field in test.text_input]
    assert [tab.label.split(": ")[-1] for tab in test.tabs] == [
        "Transcribe",
        "History",
        "Settings",
    ]


def _history_labels() -> list[str]:
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    return [expander.label for expander in test.main.expander]


@pytest.mark.parametrize(
    ("mode", "shown"),
    [
        (config.TITLE_MODE_OFF, "Meeting Recording.mp4"),
        (config.TITLE_MODE_REPLACE, "Budget review"),
        (config.TITLE_MODE_APPEND, "Meeting Recording - Budget review"),
    ],
)
def test_history_shows_the_title_as_the_mode_says(mode, shown):
    _prefer(mode)
    db.add_transcription(
        "Meeting Recording.mp4", "video", "whisper-1", False, "t", title="Budget review"
    )
    db.add_transcription("untitled.wav", "audio", "whisper-1", False, "t")

    labels = _history_labels()

    assert labels[0].startswith("untitled.wav · ")  # newest first, never titled
    assert labels[1].startswith(f"{shown} · ")


_DOWNLOAD_SCRIPT = """
import streamlit as st
import app

st.session_state.stems = [
    app._download_stem("Meeting Recording.mp4", "Budget review"),
    app._download_stem("Meeting Recording.mp4", None),
]
"""


@pytest.mark.parametrize(
    ("mode", "titled"),
    [
        (config.TITLE_MODE_OFF, "transcript_Meeting Recording"),
        (config.TITLE_MODE_REPLACE, "Budget review"),
        (config.TITLE_MODE_APPEND, "Meeting Recording - Budget review"),
    ],
)
def test_downloaded_files_are_named_as_the_mode_says(mode, titled):
    _prefer(mode)

    test = AppTest.from_string(_DOWNLOAD_SCRIPT, default_timeout=_TIMEOUT).run()

    assert test.session_state.stems == [titled, "transcript_Meeting Recording"]


# --- a title made later, from History ----------------------------------------

_SAVED_COST = {
    "provider": config.PROVIDER_OPENAI,
    "transcription": {"requests": 1, "cost_usd": 0.06, "estimated": False},
    "vision": None,
    "title": None,
    "cost_usd": 0.06,
    "estimated": False,
}


def _saved_row(title=None, cost=_SAVED_COST) -> int:
    db.init_db()
    return db.add_transcription(
        "Meeting Recording.mp4",
        "video",
        "whisper-1",
        False,
        "We went over the budget.",
        cost_usd=cost["cost_usd"] if cost else None,
        usage_json=json.dumps(cost) if cost else None,
        title=title,
    )


def _run_as_browser(test: AppTest, open_entries) -> AppTest:
    """Run with the widget states a browser sends, the open entries' included.

    AppTest sends no expander state (to it an expander is a block), and a
    ``session_state["hist_<id>"] = True`` set before the run survives a change
    of the expander's identity that a browser's state does not: tests that
    opened entries that way passed while the real entry closed after a new
    title. Uses AppTest internals of Streamlit 1.56.
    """
    states = test._tree.get_widget_states()
    for entry in open_entries:
        states.widgets.append(WidgetState(id=entry.proto.id, bool_value=True))
    return test._run(states)


def _open_entry(row_id: int) -> AppTest:
    test = AppTest.from_string(_APP, default_timeout=_TIMEOUT).run()
    [entry] = test.main.expander
    return _run_as_browser(test, [entry])


def _click_title(test: AppTest) -> AppTest:
    """Click the open entry's title button; the browser still sends it open."""
    open_entries = list(test.main.expander)
    _title_button(test).click()
    return _run_as_browser(test, open_entries)


def _title_button(test: AppTest):
    return next(
        (b for b in test.button if b.key and b.key.startswith("hist_title")), None
    )


def test_an_open_entry_shows_its_transcript_read_only():
    test = _open_entry(_saved_row())
    assert [box.value for box in test.code] == ["We went over the budget."]
    # Only the names' field of the Live tab can be typed into.
    assert [field.key for field in test.text_area] == ["live_keywords"]


def test_a_saved_transcript_gets_a_title_from_history(title_requests):
    _prefer(config.TITLE_MODE_REPLACE)
    row_id = _saved_row()
    test = _open_entry(row_id)
    assert _title_button(test).label == "Make a title"

    _click_title(test)

    assert title_requests == [("We went over the budget.", config.DEFAULT_TITLE_MODEL)]
    saved = db.get_transcription(row_id)
    assert saved["title"] == "Budget review"
    # The request was paid for; it belongs to this transcript's cost.
    assert saved["cost_usd"] == pytest.approx(0.061)
    assert json.loads(saved["usage_json"])["title"]["input_tokens"] == 3_000
    # The entry stays open under its new label (Streamlit identifies an
    # expander by its label too, so the new label is a new, closed widget
    # unless it is drawn open).
    assert test.main.expander[0].label.startswith("Budget review · ")
    assert any("New title: Budget review" in s.value for s in test.success)
    assert _title_button(test).label == "New title"


def test_a_second_click_right_after_a_title_is_not_paid_again(title_requests):
    _prefer(config.TITLE_MODE_REPLACE)
    row_id = _saved_row()
    test = _click_title(_open_entry(row_id))

    _click_title(test)  # the second half of a double click

    assert len(title_requests) == 1
    # Its rerun keeps the outcome of the first on screen.
    assert any("New title: Budget review" in s.value for s in test.success)
    test.session_state[f"hist_title_done_{row_id}"] = 0.0  # long ago
    _click_title(test)
    assert len(title_requests) == 2


def test_a_new_title_adds_to_the_earlier_title_s_cost(title_requests):
    _prefer(config.TITLE_MODE_APPEND)
    cost = {
        **_SAVED_COST,
        "title": {"requests": 1, "cost_usd": 0.001},
        "cost_usd": 0.061,
    }
    row_id = _saved_row(title="部署自动化讨论", cost=cost)

    _click_title(_open_entry(row_id))

    saved = db.get_transcription(row_id)
    assert saved["title"] == "Budget review"
    assert saved["cost_usd"] == pytest.approx(0.062)
    assert json.loads(saved["usage_json"])["title"]["requests"] == 2


def test_a_failed_title_from_history_warns_and_its_cost_still_counts(monkeypatch):
    def wrong_script(transcript, api_key, model):
        error = TitleError("the model wrote it in CJK script twice")
        error.usage_records = [_TITLE_RECORD, _TITLE_RECORD]
        raise error

    monkeypatch.setattr(titles, "make_title", wrong_script)
    _prefer(config.TITLE_MODE_APPEND)
    row_id = _saved_row(title="Old title")

    test = _click_title(_open_entry(row_id))

    assert any("No new title: the model wrote it" in w.value for w in test.warning)
    saved = db.get_transcription(row_id)
    assert saved["title"] == "Old title"
    assert saved["cost_usd"] == pytest.approx(0.062)


def test_a_row_saved_before_costs_were_recorded_gets_a_title_but_no_cost(
    title_requests,
):
    _prefer(config.TITLE_MODE_REPLACE)
    row_id = _saved_row(cost=None)

    _click_title(_open_entry(row_id))

    saved = db.get_transcription(row_id)
    assert saved["title"] == "Budget review"
    # The title's cost alone would read as the price of the whole transcript.
    assert saved["cost_usd"] is None


def test_history_offers_no_title_while_titles_are_off(title_requests):
    row_id = _saved_row()

    test = _open_entry(row_id)

    assert _title_button(test) is None
    assert any(b.label == "Delete" for b in test.button)


def test_without_a_key_the_history_title_button_is_disabled(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    config.get_settings.cache_clear()
    _prefer(config.TITLE_MODE_APPEND)

    test = _open_entry(_saved_row())

    assert _title_button(test).disabled


_RUN_THEN_RETITLE_SCRIPT = """
import streamlit as st
import app
import db

db.init_db()
app.init_session_state()
if st.session_state.get("retitle"):
    app._retitle(st.session_state.run_row_id)
else:
    st.session_state.original_filename = "Meeting Recording.mp4"
    st.session_state.audio_path = st.session_state.audio
    app.run_transcription("OpenAI API", "whisper-1", False, "audio")
st.session_state.stem = app._download_stem(
    st.session_state.original_filename, st.session_state.run_title
)
"""


def test_a_new_title_for_the_row_just_made_renames_its_downloads_too(
    tmp_path, engines, monkeypatch
):
    answers = iter(["First title", "Second title"])
    monkeypatch.setattr(
        titles, "make_title", lambda t, k, m: (next(answers), [_TITLE_RECORD])
    )
    _prefer(config.TITLE_MODE_REPLACE)
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    test = AppTest.from_string(_RUN_THEN_RETITLE_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["audio"] = audio
    test.run()
    assert test.session_state.stem == "First title"

    test.session_state["retitle"] = True
    test.run()

    assert test.session_state.stem == "Second title"


def test_a_title_that_fails_in_history_leaves_the_open_result_its_name(
    tmp_path, engines, monkeypatch
):
    asked = []

    def first_then_none(transcript, api_key, model):
        asked.append(model)
        if len(asked) > 1:
            raise TitleError("OpenAI returned no title")
        return "First title", [_TITLE_RECORD]

    monkeypatch.setattr(titles, "make_title", first_then_none)
    _prefer(config.TITLE_MODE_REPLACE)
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    test = AppTest.from_string(_RUN_THEN_RETITLE_SCRIPT, default_timeout=_TIMEOUT)
    test.session_state["audio"] = audio
    test.run()

    test.session_state["retitle"] = True
    test.run()

    # The row keeps its title, and so do the downloads of the result still open.
    assert len(asked) == 2
    assert test.session_state.stem == "First title"


def _click_in_entry(test: AppTest, label: str) -> AppTest:
    """Click a button in the open entry; the browser still sends it open."""
    open_entries = list(test.main.expander)
    next(b for b in test.button if b.label == label).click()
    return _run_as_browser(test, open_entries)


def _row_with(block, kind: str) -> list[str]:
    """The labels of the elements in one row with the first element of that kind."""
    children = list(block.children.values())
    if any(child.type == kind for child in children):
        return [getattr(child, "label", "") for child in children]
    for child in children:
        found = _row_with(child, kind) if hasattr(child, "children") else []
        if found:
            return found
    return []


def test_delete_stands_in_the_row_with_the_downloads(title_requests):
    """The owner, 2026-12-06: side by side, not one under the other."""
    row_id = _saved_row()
    test = _open_entry(row_id)

    row = _row_with(test.main, "download_button")

    assert row[0] == "Download transcript (.txt)"
    assert row[-1] == "Delete"

    # Asked, Delete leaves the row: the question stands under it, and the
    # second click of a double click finds nothing where Delete was.
    test = _click_in_entry(test, "Delete")
    assert "Delete" not in _row_with(test.main, "download_button")
    assert db.get_transcription(row_id) is not None


def test_deleting_a_history_entry_asks_once(title_requests):
    row_id = _saved_row()
    test = _open_entry(row_id)

    test = _click_in_entry(test, "Delete")

    assert db.get_transcription(row_id) is not None  # only asked so far
    assert any("Delete this transcript for good?" in w.value for w in test.warning)
    keys = [b.key for b in test.button]
    # Cancel first: the answer that changes nothing is the nearest one.
    assert keys.index(f"hist_keep_{row_id}") < keys.index(f"hist_del_yes_{row_id}")

    test = _click_in_entry(test, "Cancel")

    assert db.get_transcription(row_id) is not None
    assert any(b.label == "Delete" for b in test.button)

    test = _click_in_entry(test, "Delete")
    test = _click_in_entry(test, "Yes, delete")

    assert db.get_transcription(row_id) is None
    assert not test.main.expander
