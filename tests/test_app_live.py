"""Headless checks of the Live tab (no browser, no network, no live session)."""

import json

import pytest
from streamlit.testing.v1 import AppTest

import ask
import config
import db
import live

# The page opens its database before it draws anything: what every live
# transcript starts with is kept there, and set in the sidebar's Settings.
_SCRIPT = """
import streamlit as st
import app
import db

db.init_db()
with st.sidebar:
    app.render_live_settings(st.session_state.get("locked", False))
app.render_live_tab(st.session_state.get("locked", False))
"""

_TEXT = "(0:01) Dobro veče.\n\n(0:07) Can you do ten percent off?\n\n"
_FILE = "C:/data/live/live 2026-12-04 23-30-00.txt"


def _status(state: str, **changes) -> dict:
    return {
        "state": state,
        "transcript": _FILE,
        "source": "capture",
        "model": config.LIVE_MODEL,
        "languages": ["sr", "en"],
        "started_at": "2026-12-04 23:30:00",
        "seconds": 125.0,
        "seconds_sent": 90.0,
        "paragraphs": 2,
        "cost_usd": 0.0255,
        "last": "(0:07) Can you do ten percent off?",
        "tail": "",
        "message": "",
        **changes,
    }


@pytest.fixture
def session(monkeypatch) -> dict:
    """A stand-in for the live session: what the tab would see and what it does."""
    world = {"running": False, "status": None, "text": "", "started": [], "stopped": 0}
    world["delays"] = []
    world["who"] = []

    def start(key, languages, keywords, microphone, delay, who):
        world["started"].append((key, languages, keywords, microphone))
        world["delays"].append(delay)
        world["who"].append(who)
        if world.get("problem"):
            return world["problem"]
        world["running"] = True
        world["status"] = _status(live.STATE_RUNNING, paragraphs=0, cost_usd=0.0)
        return None

    def stop():
        world["stopped"] += 1
        world["running"] = False
        world["status"] = _status(live.STATE_STOPPED)
        return True

    monkeypatch.setattr(live, "is_running", lambda: world["running"])
    monkeypatch.setattr(live, "read_status", lambda: world["status"])
    monkeypatch.setattr(live, "read_text", lambda path: world["text"] if path else "")
    monkeypatch.setattr(live, "start_process", start)
    monkeypatch.setattr(live, "stop_and_wait", stop)
    return world


def _run(**state: object) -> AppTest:
    test = AppTest.from_string(_SCRIPT)
    for key, value in state.items():
        test.session_state[key] = value
    return test.run()


def _button(test: AppTest, key: str):
    return next(button for button in test.button if button.key == key)


def _texts(test: AppTest) -> str:
    return "\n".join(str(element.value) for element in [*test.markdown, *test.caption])


def _copy_all(test: AppTest) -> list[str]:
    """What each "Copy all" button on the page would put on the clipboard."""
    return [json.loads(button.proto.json) for button in test.get("bidi_component")]


def test_before_any_session_the_tab_offers_start_and_says_what_it_costs(session):
    test = _run()

    assert not _button(test, "live_start").disabled
    assert "per hour of speech" in _texts(test)
    assert "silence is not sent" in _texts(test)
    # Nothing to ask about yet, and nothing was started by drawing the tab.
    assert not test.chat_input
    assert session["started"] == []
    assert not test.exception


def test_start_passes_the_settings_and_the_running_session_is_shown(session):
    test = _run()
    test.text_input(key="live_keywords").set_value("Smart Scan, Teams")
    session["text"] = _TEXT

    _button(test, "live_start").click().run()

    # The owner's meetings are in these three until somebody sets others.
    assert session["started"] == [
        ("test-key", ("sr", "en", "mk"), ("Smart Scan", "Teams"), True)
    ]
    assert session["delays"] == [config.DEFAULT_LIVE_DELAY]
    assert session["who"] == [True]
    assert test.code[0].value == _TEXT.rstrip()
    assert "Listening since 2026-12-04 23:30:00" in _texts(test)
    assert [button.key for button in test.button] == ["live_stop"]
    assert not test.exception


def test_the_tab_says_what_is_set_and_where_to_change_it(session):
    test = _run()

    said = _texts(test)
    assert (
        "Languages: sr, en, mk · the model's delay: low · "
        "who speaks is marked (Me / Them). To change these, open **Settings**"
    ) in said
    # Not on the tab any more: one place to set them.
    assert [field.key for field in test.main.text_input] == ["live_keywords"]
    assert not test.main.selectbox

    test.checkbox(key="live_microphone").uncheck().run()

    assert "who speaks is not marked without the microphone" in _texts(test)


def test_env_fills_the_settings_and_the_microphone_can_be_left_out(
    session, monkeypatch
):
    monkeypatch.setenv("LIVE_LANGUAGES", "mk")
    monkeypatch.setenv("LIVE_DELAY", "high")
    monkeypatch.setenv("LIVE_WHO", "false")
    config.get_settings.cache_clear()
    test = _run()
    assert test.sidebar.text_input(key="live_languages").value == "mk"
    assert test.sidebar.selectbox(key="live_delay").value == "high"
    assert not test.sidebar.checkbox(key="live_who_box").value
    assert "who speaks is not marked." in _texts(test)

    test.checkbox(key="live_microphone").uncheck()
    _button(test, "live_start").click().run()

    assert session["started"] == [("test-key", ("mk",), (), False)]
    assert (session["delays"], session["who"]) == (["high"], [False])
    # A start stores nothing: what is kept is what Settings was told.
    assert db.get_preferences() == {}


def test_what_is_set_in_the_sidebar_is_kept_and_starts_the_next_session(
    session, monkeypatch
):
    """The first real session ran with no language named; part of it was not Latin."""
    monkeypatch.setenv("LIVE_LANGUAGES", "mk")
    config.get_settings.cache_clear()
    test = _run()
    test.sidebar.text_input(key="live_languages").set_value("EN; sr").run()
    test.sidebar.selectbox(key="live_delay").set_value("medium").run()
    test.sidebar.checkbox(key="live_who_box").uncheck().run()

    assert db.get_preferences() == {
        "live_languages": "en, sr",
        "live_delay": "medium",
        "live_who": "off",
    }
    # The field shows what was understood.
    assert test.sidebar.text_input(key="live_languages").value == "en, sr"
    # Another visit: a new browser session.
    again = _run()
    assert again.sidebar.text_input(key="live_languages").value == "en, sr"
    assert again.sidebar.selectbox(key="live_delay").value == "medium"
    assert not again.sidebar.checkbox(key="live_who_box").value

    _button(again, "live_start").click().run()

    assert session["started"] == [("test-key", ("en", "sr"), (), True)]
    assert (session["delays"], session["who"]) == (["medium"], [False])
    assert not again.exception


def test_who_speaks_can_be_switched_back_on(session):
    test = _run()
    test.sidebar.checkbox(key="live_who_box").uncheck().run()
    # The tab follows at once, in the same visit.
    assert "who speaks is not marked." in _texts(test)
    test.sidebar.checkbox(key="live_who_box").check().run()
    assert "who speaks is marked (Me / Them)." in _texts(test)

    _button(test, "live_start").click().run()

    assert db.get_preferences() == {"live_who": "on"}
    assert session["who"] == [True]


def test_an_emptied_languages_field_means_any_language_and_is_kept(
    session, monkeypatch
):
    """It fell back to LIVE_LANGUAGES, holding a German call to Serbian and English."""
    monkeypatch.setenv("LIVE_LANGUAGES", "sr,en")
    config.get_settings.cache_clear()
    test = _run()
    test.sidebar.text_input(key="live_languages").set_value("").run()

    assert db.get_preferences() == {"live_languages": ""}
    again = _run()
    assert again.sidebar.text_input(key="live_languages").value == ""
    assert "Languages: any ·" in _texts(again)

    _button(again, "live_start").click().run()

    # An empty tuple: `live.start_process` turns it into --any-language.
    assert session["started"] == [("test-key", (), (), True)]
    assert not again.exception


def test_an_emptied_terms_field_means_none_whatever_the_settings_say(
    session, monkeypatch
):
    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan")
    config.get_settings.cache_clear()
    test = _run()
    assert test.text_input(key="live_keywords").value == "Smart Scan"
    test.text_input(key="live_keywords").set_value("")

    _button(test, "live_start").click().run()

    assert session["started"][0][2] == ()


def test_the_delay_is_envs_until_one_was_chosen_or_is_no_longer_offered(
    session, monkeypatch
):
    monkeypatch.setenv("LIVE_DELAY", "high")
    config.get_settings.cache_clear()
    assert _run().sidebar.selectbox(key="live_delay").value == "high"

    db.set_preference("live_delay", "a level since removed")
    test = _run()

    assert test.sidebar.selectbox(key="live_delay").value == "high"
    assert not test.exception


def test_a_language_the_model_does_not_take_is_not_saved_and_nothing_starts(session):
    test = _run()
    test.sidebar.text_input(key="live_languages").set_value("sr, xx").run()

    assert "Not a language the live model takes: xx" in test.sidebar.error[0].value
    assert db.get_preferences() == {}

    _button(test, "live_start").click().run()

    assert any("does not take xx" in error.value for error in test.main.error)
    assert session["started"] == []
    # Corrected, it is saved and the complaint is gone.
    test.sidebar.text_input(key="live_languages").set_value("sr").run()
    assert db.get_preferences() == {"live_languages": "sr"}
    assert not test.sidebar.error


def test_a_session_that_cannot_start_says_why(session):
    session["problem"] = "Capturing this computer's sound needs the `live` extra"
    test = _run()

    _button(test, "live_start").click().run()

    assert "needs the `live` extra" in test.error[0].value
    assert _button(test, "live_start")  # still offered


def test_without_a_key_start_is_locked_and_the_tab_says_what_is_missing(
    session, monkeypatch
):
    monkeypatch.delenv("OPENAI_API_KEY")
    config.get_settings.cache_clear()

    test = _run()

    assert _button(test, "live_start").disabled
    assert "needs an OpenAI API key" in test.warning[0].value


def test_a_running_session_shows_its_text_the_unfinished_words_and_its_cost(session):
    session.update(
        running=True,
        status=_status(live.STATE_RUNNING, tail="and what about the"),
        text=_TEXT,
    )

    test = _run()

    assert test.code[0].value == _TEXT.rstrip()
    assert "… and what about the" in [text.value for text in test.text]
    summary = _texts(test)
    assert "2:05 · 1.5 min of speech sent · ≈ $0.03" in summary
    assert not test.exception


def test_a_session_that_is_still_connecting_says_so(session):
    session.update(
        running=True, status=_status(live.STATE_STARTING, connected=False, seconds=0)
    )

    test = _run()

    assert "Connecting to OpenAI" in _texts(test)
    assert "Listening since" not in _texts(test)
    assert [button.key for button in test.button] == ["live_stop"]


def test_a_connection_that_is_away_is_said_on_the_tab(session):
    session.update(
        running=True, status=_status(live.STATE_RUNNING, connected=False), text=_TEXT
    )

    test = _run()

    assert "being opened again" in test.warning[0].value
    assert test.code[0].value == _TEXT.rstrip()


def test_before_the_first_words_the_box_says_so(session):
    session.update(running=True, status=_status(live.STATE_RUNNING, paragraphs=0))

    test = _run()

    assert test.code[0].value == "Nothing has been said yet."
    # The line that stands in for no text is not something to copy.
    assert _copy_all(test) == []


def test_copy_all_stands_outside_the_box_and_holds_the_text_as_it_is_now(session):
    # The copy button of the text itself scrolls away with it: this one is its
    # own element, drawn before the box, and gets each newer text.
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)

    test = _run()

    assert _copy_all(test) == [_TEXT.rstrip()]
    button = test.get("bidi_component")[0]
    box = test.code[0]
    assert button.proto.component_name == "live_copy_all"
    assert "Copy all" in button.proto.html_content
    assert "clipboard.writeText" in button.proto.js_content
    kinds = [element.type for element in test.main]
    assert kinds.index("bidi_component") < kinds.index(box.type)

    session["text"] = _TEXT + "(0:15) Yes, we can.\n\n"
    test.run()

    assert _copy_all(test) == [_TEXT + "(0:15) Yes, we can."]
    assert not test.exception


def test_stop_ends_the_session_and_its_transcript_stays_on_the_tab(session):
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()

    _button(test, "live_stop").click().run()

    assert session["stopped"] == 1
    assert "The last session" in _texts(test)
    assert "stopped" in _texts(test)
    assert test.code[0].value == _TEXT.rstrip()
    assert _copy_all(test) == [_TEXT.rstrip()]
    assert _button(test, "live_start")
    assert not test.exception


def test_stop_keeps_what_was_chosen_and_typed_on_the_tab(session):
    """The rerun after Stop reset the answer model, and the form its fields."""
    test = _run()
    test.text_input(key="live_keywords").set_value("Teams")
    session["text"] = _TEXT
    _button(test, "live_start").click().run()
    nano = config.ANSWER_MODELS[1]
    test.selectbox(key="live_answer_model").set_value(nano).run()

    _button(test, "live_stop").click().run()

    assert test.selectbox(key="live_answer_model").value == nano
    assert test.text_input(key="live_keywords").value == "Teams"
    assert not test.exception


def test_a_stop_that_takes_longer_than_its_wait_says_so(session, monkeypatch):
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    monkeypatch.setattr(live, "stop_and_wait", lambda: False)
    test = _run()

    _button(test, "live_stop").click().run()

    assert "still finishing" in test.info[0].value
    assert [button.key for button in test.button] == ["live_stop"]


def test_a_transcript_that_was_moved_is_said_to_be_gone(session):
    session["status"] = _status(live.STATE_STOPPED)  # its file gives no text

    test = _run()

    assert f"Its transcript is no longer at `{_FILE}`" in _texts(test)
    assert not test.code


def test_a_failed_session_shows_what_stopped_it_and_what_it_has(session):
    session.update(
        status=_status(live.STATE_FAILED, message="OpenAI credit exhausted"),
        text=_TEXT,
    )

    test = _run()

    assert "OpenAI credit exhausted" in test.error[0].value
    assert test.code[0].value == _TEXT.rstrip()


def test_a_session_in_which_nothing_was_said_has_no_text_to_show(session):
    session["status"] = _status(live.STATE_STOPPED, transcript="", paragraphs=0)

    test = _run()

    assert "Nothing was said in it." in _texts(test)
    assert not test.code
    assert _copy_all(test) == []
    assert not test.chat_input


def test_a_question_is_answered_from_the_transcript_as_it_stands(session, monkeypatch):
    asked = []

    def answer(transcript, question, key, model, earlier):
        asked.append((transcript, question, key, model, list(earlier)))
        return f"Answer {len(asked)}", {"cost_usd": 0.004, "kind": "answer"}

    monkeypatch.setattr(ask, "answer", answer)
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()

    test.chat_input[0].set_value("What did they ask?").run()

    assert asked == [
        (_TEXT, "What did they ask?", "test-key", config.DEFAULT_ANSWER_MODEL, [])
    ]
    said = [message.markdown[0].value for message in test.chat_message]
    assert said == ["What did they ask?", "Answer 1"]
    assert "Answers so far: $0.0040" in _texts(test)

    # The next question carries the first one and its answer, and the text
    # the transcript has reached by then.
    session["text"] = _TEXT + "(0:20) Fifteen, then.\n\n"
    test.chat_input[0].set_value("And now?").run()

    assert asked[1][0].endswith("(0:20) Fifteen, then.\n\n")
    assert asked[1][4] == [
        {"role": "user", "content": "What did they ask?"},
        {"role": "assistant", "content": "Answer 1"},
    ]
    said = [message.markdown[0].value for message in test.chat_message]
    assert said == ["What did they ask?", "Answer 1", "And now?", "Answer 2"]
    assert "Answers so far: $0.0080" in _texts(test)
    assert not test.exception


def test_an_answer_that_fails_is_shown_and_not_kept(session, monkeypatch):
    from exceptions import AnswerError

    def answer(*args):
        raise AnswerError("Cannot reach OpenAI — check the internet connection.")

    monkeypatch.setattr(ask, "answer", answer)
    session.update(status=_status(live.STATE_STOPPED), text=_TEXT)
    test = _run()

    test.chat_input[0].set_value("What was agreed?").run()

    assert "Cannot reach OpenAI" in test.error[0].value
    assert test.session_state.live_chat == []


def test_an_answer_that_came_back_empty_is_still_counted_as_paid(session, monkeypatch):
    from exceptions import AnswerError

    def answer(*args):
        error = AnswerError("The model gave no answer; ask again.")
        error.usage_record = {"cost_usd": 0.01}
        raise error

    monkeypatch.setattr(ask, "answer", answer)
    session.update(status=_status(live.STATE_STOPPED), text=_TEXT)
    test = _run()

    test.chat_input[0].set_value("What was agreed?").run()

    assert "gave no answer" in test.error[0].value
    assert "Answers so far: $0.01" in _texts(test)


def test_no_request_is_paid_for_a_question_about_nothing(session, monkeypatch):
    asked = []
    monkeypatch.setattr(ask, "answer", lambda *args: asked.append(args))
    session.update(running=True, status=_status(live.STATE_RUNNING, paragraphs=0))
    test = _run()

    test.chat_input[0].set_value("What did they say?").run()

    assert asked == []
    assert "Nothing has been said yet" in test.info[0].value


def test_a_status_that_cannot_be_read_for_a_moment_keeps_the_answers(session):
    """The file is replaced every second; one failed read wiped what was paid for."""
    session.update(status=_status(live.STATE_STOPPED), text=_TEXT)
    chat = [{"role": "user", "content": "kept question"}]
    test = _run(live_chat_for=_FILE, live_chat=chat, live_chat_cost=0.5)

    session["status"] = None
    test.run()
    session["status"] = _status(live.STATE_STOPPED)
    test.run()

    assert [m.markdown[0].value for m in test.chat_message] == ["kept question"]
    assert test.session_state.live_chat_cost == 0.5
    assert not test.exception


def test_the_questions_of_one_session_do_not_follow_into_the_next(session):
    session.update(status=_status(live.STATE_STOPPED), text=_TEXT)
    test = _run(
        live_chat_for=_FILE,
        live_chat=[{"role": "user", "content": "old question"}],
        live_chat_cost=0.5,
    )
    assert [m.markdown[0].value for m in test.chat_message] == ["old question"]

    session["status"] = _status(live.STATE_STOPPED, transcript=_FILE + "2")
    test.run()

    assert not test.chat_message
    assert test.session_state.live_chat_cost == 0.0


def test_while_a_recording_is_transcribed_the_controls_are_locked(session):
    session.update(status=_status(live.STATE_STOPPED), text=_TEXT)

    test = _run(locked=True)

    assert _button(test, "live_start").disabled
    assert test.chat_input[0].disabled
