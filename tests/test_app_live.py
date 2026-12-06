"""Headless checks of the Live tab (no browser, no network, no live session)."""

import json

import pytest
from streamlit.testing.v1 import AppTest

import ask
import config
import db
import live

# The page opens its database before it draws anything: what every live
# transcript starts with is kept there, and set on the Settings tab. As on the
# page, Settings is filled first and stands last.
_SCRIPT = """
import streamlit as st
import app
import db

db.init_db()
tab, settings = st.tabs(["Live", "Settings"])
with settings:
    app.render_live_settings(st.session_state.get("locked", False))
with tab:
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
    world["quiet"] = []
    world["windows"] = []
    world["checks"] = []
    world["pauses"] = []
    world["paused"] = False
    world["marks"] = 0

    def start(key, languages, keywords, microphone, delay, who, quiet, window, pause):
        world["started"].append((key, languages, keywords, microphone))
        world["delays"].append(delay)
        world["who"].append(who)
        world["quiet"].append(quiet)
        world["windows"].append(window)
        world["pauses"].append(pause)
        if world.get("problem"):
            return world["problem"]
        if world.get("dies"):
            # Up for an instant, then gone: the page never draws it running.
            world["status"] = _status(live.STATE_FAILED, message=world["dies"])
            return None
        world["running"] = True
        world["status"] = _status(live.STATE_RUNNING, paragraphs=0, cost_usd=0.0)
        return None

    def pause(paused: bool):
        def ask() -> bool:
            world["paused"] = paused
            return True

        return ask

    def mark(words: str = "") -> bool:
        world["marks"] += 1
        return True

    monkeypatch.setattr(live, "pause_asked", lambda: world["paused"])
    monkeypatch.setattr(live, "request_pause", pause(True))
    monkeypatch.setattr(live, "request_resume", pause(False))
    monkeypatch.setattr(live, "request_mark", mark)

    def stop():
        world["stopped"] += 1
        world["running"] = False
        world["status"] = _status(live.STATE_STOPPED)
        return True

    monkeypatch.setattr(live, "is_running", lambda: world["running"])
    monkeypatch.setattr(live, "read_status", lambda: world["status"])
    monkeypatch.setattr(live, "read_text", lambda path: world["text"] if path else "")

    def check(microphone):
        world["checks"].append(microphone)
        return world["heard"]

    monkeypatch.setattr(live, "start_process", start)
    monkeypatch.setattr(live, "stop_and_wait", stop)
    monkeypatch.setattr(live, "check_process", check)
    return world


def _run(**state: object) -> AppTest:
    test = AppTest.from_string(_SCRIPT)
    for key, value in state.items():
        test.session_state[key] = value
    return test.run()


def _button(test: AppTest, key: str):
    return next(button for button in test.button if button.key == key)


def _settings(test: AppTest):
    """The Settings tab of the tests' page."""
    return test.tabs[1]


def _tab(test: AppTest):
    """The Live tab of the tests' page."""
    return test.tabs[0]


def _texts(test: AppTest) -> str:
    """What the page says in words: its texts, and the lines that fold a part away."""
    said = [str(element.value) for element in [*test.markdown, *test.caption]]
    return "\n".join(said + [fold.label for fold in test.expander])


_RUNNING_BUTTONS = ["live_stop", "live_pause", "live_mark"]


def _start(test: AppTest) -> AppTest:
    """Press Start, and draw the page once more, as its next second does.

    Start draws the page anew from its middle. This test page keeps what the
    interrupted run had drawn wherever the new run puts a box in a box's
    place (the row of buttons where the start form was); a browser does
    not. The next run shows the page as a browser has it.
    """
    _button(test, "live_start").click().run()
    return test.run()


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

    _start(test)

    # No language is named until somebody sets theirs in Settings.
    assert session["started"] == [("test-key", (), ("Smart Scan", "Teams"), True)]
    assert session["delays"] == [config.DEFAULT_LIVE_DELAY]
    assert session["who"] == [True]
    assert session["pauses"] == [config.DEFAULT_LIVE_PARAGRAPH_PAUSE]
    assert test.code[0].value == _TEXT.rstrip()
    assert "Listening since 2026-12-04 23:30:00" in _texts(test)
    assert [button.key for button in test.button] == _RUNNING_BUTTONS
    assert not test.exception


def test_a_running_session_says_what_it_started_with_and_that_it_keeps_it(session):
    """Changed in the middle of a session, the language and the delay did nothing."""
    session.update(running=True, text=_TEXT)
    session["status"] = _status(
        live.STATE_RUNNING, delay="xhigh", who=True, paragraph_pause=2.5
    )

    said = _texts(_run())

    assert (
        "Languages: sr, en · a paragraph ends after 2.5 s of quiet · the model's "
        "delay: xhigh · who speaks is marked. This session keeps what it started "
        "with; a change on the Settings tab holds from the next Start."
    ) in said


def test_a_session_can_be_paused_and_goes_on_from_the_tab(session):
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()

    _button(test, "live_pause").click().run()

    assert session["paused"]
    assert [button.key for button in test.button] == [
        "live_stop",
        "live_resume",
        "live_mark",
    ]
    assert "nothing is heard or transcribed until **Resume**" in test.warning[0].value
    assert "Paused · started 2026-12-04 23:30:00" in _texts(test)
    # The text so far stays where it was.
    assert test.code[0].value == _TEXT.rstrip()

    _button(test, "live_resume").click().run()

    assert not session["paused"]
    assert [button.key for button in test.button] == _RUNNING_BUTTONS
    assert not test.warning and not test.exception


def test_a_pause_made_elsewhere_shows_on_the_tab(session):
    """The small window and `live --pause` pause the same session."""
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()
    session["paused"] = True

    test.run()

    assert "live_resume" in [button.key for button in test.button]


def test_a_moment_is_marked_from_the_tab(session):
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()

    _button(test, "live_mark").click().run()

    assert session["marks"] == 1
    assert [button.key for button in test.button] == _RUNNING_BUTTONS
    assert not test.exception


def test_the_tab_says_what_is_set_and_where_to_change_it(session):
    test = _run()

    said = _texts(test)
    assert (
        "Languages: any · a paragraph ends after 1 s of quiet · the model's "
        "delay: low · who speaks is marked (Me / Them). To change these, open "
        "the **Settings** tab."
    ) in said
    # Not on the tab any more: one place to set them.
    assert [field.key for field in _tab(test).text_input] == ["live_keywords"]
    assert not _tab(test).selectbox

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
    assert _settings(test).text_input(key="live_languages").value == "mk"
    assert _settings(test).selectbox(key="live_delay").value == "high"
    assert not _settings(test).checkbox(key="live_who_box").value
    assert "who speaks is not marked." in _texts(test)

    test.checkbox(key="live_microphone").uncheck()
    _button(test, "live_start").click().run()

    assert session["started"] == [("test-key", ("mk",), (), False)]
    assert (session["delays"], session["who"]) == (["high"], [False])
    # A start stores nothing: what is kept is what Settings was told.
    assert db.get_preferences() == {}


def test_what_is_set_in_settings_is_kept_and_starts_the_next_session(
    session, monkeypatch
):
    """The first real session ran with no language named; part of it was not Latin."""
    monkeypatch.setenv("LIVE_LANGUAGES", "mk")
    config.get_settings.cache_clear()
    test = _run()
    _settings(test).text_input(key="live_languages").set_value("EN; sr").run()
    _settings(test).selectbox(key="live_delay").set_value("medium").run()
    _settings(test).checkbox(key="live_who_box").uncheck().run()

    assert db.get_preferences() == {
        "live_languages": "en, sr",
        "live_delay": "medium",
        "live_who": "off",
    }
    # The field shows what was understood.
    assert _settings(test).text_input(key="live_languages").value == "en, sr"
    # Another visit: a new browser session.
    again = _run()
    assert _settings(again).text_input(key="live_languages").value == "en, sr"
    assert _settings(again).selectbox(key="live_delay").value == "medium"
    assert not _settings(again).checkbox(key="live_who_box").value

    _button(again, "live_start").click().run()

    assert session["started"] == [("test-key", ("en", "sr"), (), True)]
    assert (session["delays"], session["who"]) == (["medium"], [False])
    assert not again.exception


def test_who_speaks_can_be_switched_back_on(session):
    test = _run()
    _settings(test).checkbox(key="live_who_box").uncheck().run()
    # The tab follows at once, in the same visit.
    assert "who speaks is not marked." in _texts(test)
    _settings(test).checkbox(key="live_who_box").check().run()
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
    _settings(test).text_input(key="live_languages").set_value("").run()

    assert db.get_preferences() == {"live_languages": ""}
    again = _run()
    assert _settings(again).text_input(key="live_languages").value == ""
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
    assert _settings(_run()).selectbox(key="live_delay").value == "high"

    db.set_preference("live_delay", "a level since removed")
    test = _run()

    assert _settings(test).selectbox(key="live_delay").value == "high"
    assert not test.exception


def test_a_language_the_model_does_not_take_is_not_saved_and_nothing_starts(session):
    test = _run()
    _settings(test).text_input(key="live_languages").set_value("sr, xx").run()

    assert "Not a language the live model takes: xx" in _settings(test).error[0].value
    assert db.get_preferences() == {}

    _button(test, "live_start").click().run()

    assert any("does not take xx" in error.value for error in _tab(test).error)
    assert session["started"] == []
    # Corrected, it is saved and the complaint is gone.
    _settings(test).text_input(key="live_languages").set_value("sr").run()
    assert db.get_preferences() == {"live_languages": "sr"}
    assert not _settings(test).error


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
    assert [button.key for button in test.button] == _RUNNING_BUTTONS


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
    # This page saw it run: its text is what one wants next, so it is open.
    assert test.expander[0].proto.expanded
    assert not test.exception


def test_the_last_session_is_one_closed_line_when_the_page_is_opened_anew(session):
    """The owner: "I start the app again and the previous recording is still there"."""
    session.update(status=_status(live.STATE_STOPPED), text=_TEXT)

    test = _run()

    [last] = test.expander
    assert not last.proto.expanded
    assert last.label == (
        "**The last session** · started 2026-12-04 23:30:00 · stopped · "
        "2:05 · 1.5 min of speech sent · ≈ $0.03"
    )
    # Everything of it is still there, inside: the text, the copy, the questions.
    assert last.code[0].value == _TEXT.rstrip()
    assert last.chat_input
    assert _button(test, "live_start")


def test_a_session_started_here_that_ends_at_once_is_shown_open(session):
    """It never drew as running: Start itself is what the page saw of it."""
    session.update(dies="The connection to OpenAI was refused.", text=_TEXT)
    test = _run()

    _start(test)

    assert session["started"] and not session["running"]
    assert test.expander[0].proto.expanded
    assert "was refused" in test.error[0].value


def test_stop_keeps_what_was_chosen_and_typed_on_the_tab(session):
    """The rerun after Stop reset the answer model, and the form its fields."""
    test = _run()
    test.text_input(key="live_keywords").set_value("Teams")
    session["text"] = _TEXT
    _start(test)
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
    assert [button.key for button in test.button] == _RUNNING_BUTTONS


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


# --- ending by itself, the small window, the test of the sound ----------------


def test_a_session_is_told_when_to_end_by_itself_and_to_show_its_window(session):
    test = _run()

    assert "It stops by itself after 10 minutes without speech." in _texts(test)
    assert _settings(test).number_input(key="live_quiet_box").value == 10
    assert _settings(test).checkbox(key="live_window_box").value

    _button(test, "live_start").click().run()

    assert (session["quiet"], session["windows"]) == ([10.0], [True])
    # Nothing was chosen, so nothing is stored.
    assert db.get_preferences() == {}


def test_the_pause_that_ends_a_paragraph_is_set_once_and_given_to_each_session(
    session, monkeypatch
):
    """A speaker who stops to think got a paragraph for every half sentence."""
    monkeypatch.setenv("LIVE_PARAGRAPH_PAUSE", "1.5")
    config.get_settings.cache_clear()
    test = _run()
    box = _settings(test).number_input(key="live_pause_box")
    assert (box.value, box.min, box.max, box.step) == (1.5, 0.5, 5.0, 0.5)
    assert "a paragraph ends after 1.5 s of quiet" in _texts(test)

    box.set_value(2.5).run()

    assert db.get_preferences() == {"live_paragraph_pause": "2.5"}
    # The tab follows at once, and so does another visit.
    assert "a paragraph ends after 2.5 s of quiet" in _texts(test)
    again = _run()
    assert _settings(again).number_input(key="live_pause_box").value == 2.5

    _button(again, "live_start").click().run()

    assert session["pauses"] == [2.5]
    assert not again.exception


def test_the_quiet_minutes_and_the_window_are_kept_from_settings(session):
    test = _run()
    _settings(test).number_input(key="live_quiet_box").set_value(0.0).run()
    _settings(test).checkbox(key="live_window_box").uncheck().run()

    assert db.get_preferences() == {"live_quiet_stop": "0", "live_window": "off"}
    # The tab follows at once.
    assert "It does not stop by itself when the meeting is over." in _texts(test)
    # Another visit: a new browser session.
    again = _run()
    assert _settings(again).number_input(key="live_quiet_box").value == 0
    assert not _settings(again).checkbox(key="live_window_box").value

    _button(again, "live_start").click().run()

    assert (session["quiet"], session["windows"]) == ([0.0], [False])

    _settings(again).number_input(key="live_quiet_box").set_value(25.0).run()
    _settings(again).checkbox(key="live_window_box").check().run()
    assert db.get_preferences() == {"live_quiet_stop": "25", "live_window": "on"}


def test_env_says_when_a_session_ends_until_settings_do(session, monkeypatch):
    monkeypatch.setenv("LIVE_QUIET_STOP_MINUTES", "25")
    monkeypatch.setenv("LIVE_WINDOW", "false")
    config.get_settings.cache_clear()
    test = _run()

    assert _settings(test).number_input(key="live_quiet_box").value == 25
    assert not _settings(test).checkbox(key="live_window_box").value
    assert "after 25 minutes without speech" in _texts(test)

    _button(test, "live_start").click().run()

    assert (session["quiet"], session["windows"]) == ([25.0], [False])


def test_a_long_silence_and_when_it_ends_the_session_are_said_on_the_tab(session):
    session.update(running=True, text=_TEXT)
    session["status"] = _status(
        live.STATE_RUNNING, quiet_seconds=30, quiet_stop_minutes=10.0
    )
    assert "No speech for" not in _texts(_run())

    session["status"] = _status(
        live.STATE_RUNNING, quiet_seconds=425, quiet_stop_minutes=10.0
    )
    said = _texts(_run())
    assert "No speech for 7 min; the session stops by itself after 10." in said

    # Told never to end by itself: nothing to announce.
    session["status"] = _status(
        live.STATE_RUNNING, quiet_seconds=425, quiet_stop_minutes=0.0
    )
    assert "No speech for" not in _texts(_run())


def test_a_session_that_ended_by_itself_says_so_on_the_tab(session):
    why = "Stopped by itself: nothing was said for 10 minutes."
    session.update(status=_status(live.STATE_STOPPED, message=why), text=_TEXT)

    test = _run()

    assert why in _texts(test)
    assert not test.error


def _side(heard: bool, device: str, peak: float | None = -21.5) -> dict:
    return {
        "device": device,
        "heard": heard,
        "loud_seconds": 3.2 if heard else 0.0,
        "peak_rms": 2700 if heard else 0,
        "peak_dbfs": peak if heard else None,
    }


def _part(side: str, level: str, message: str) -> dict:
    return {"side": side, "level": level, "message": message}


def test_the_sound_can_be_tested_before_a_session_is_started(session):
    arrives, hears = "The speakers' sound arrives.", "The microphone hears you."
    session["heard"] = {
        "status": "checked",
        "speakers": _side(True, "Headphones"),
        "microphone": _side(True, "Headset microphone"),
        "parts": [
            _part("speakers", live.CHECK_OK, arrives),
            _part("microphone", live.CHECK_OK, hears),
        ],
        "message": f"{arrives} {hears}",
    }
    test = _run()
    assert not test.success

    _button(test, "live_check").click().run()

    assert session["checks"] == [True]
    # A line a device.
    assert [box.value for box in test.success] == [arrives, hears]
    levels = _texts(test)
    assert "Speakers: 3.2 s of sound, -21.5 dBFS at its loudest" in levels
    assert "Microphone: 3.2 s of sound, -21.5 dBFS at its loudest" in levels
    # Nothing was started by it, and the answer stays through the next click.
    assert session["started"] == []
    test.text_input(key="live_keywords").set_value("Teams").run()
    assert [box.value for box in test.success] == [arrives, hears]

    _start(test)

    assert session["started"] and not test.success


def test_a_test_in_which_nothing_played_says_so_without_calling_it_a_fault(session):
    """The owner spoke, was heard, and read one yellow box as "it does not work"."""
    hears = "The microphone hears you (Headset microphone)."
    silent = "Nothing was playing through the speakers (Speakers) while it listened."
    session["heard"] = {
        "status": "checked",
        "speakers": _side(False, "Speakers"),
        "microphone": _side(True, "Headset microphone"),
        "parts": [
            _part("microphone", live.CHECK_OK, hears),
            _part("speakers", live.CHECK_NOTE, silent),
        ],
        "message": f"{hears} {silent}",
    }
    test = _run()

    _button(test, "live_check").click().run()

    # What worked is said as working, and the silent speakers are a note.
    assert [box.value for box in test.success] == [hears]
    assert [box.value for box in test.info] == [silent]
    assert not test.warning
    assert "Speakers: 0 s of sound, no signal at all" in _texts(test)

    # No microphone on this computer: that is to be put right, and said so.
    arrives, none = "The speakers' sound arrives.", "No microphone was found."
    session["heard"] = {
        "status": "checked",
        "speakers": _side(True, "Speakers"),
        "microphone": None,
        "parts": [
            _part("speakers", live.CHECK_OK, arrives),
            _part("microphone", live.CHECK_PROBLEM, none),
        ],
        "message": f"{arrives} {none}",
    }
    _button(test, "live_check").click().run()
    assert [box.value for box in test.warning] == [none]

    # Left out on purpose: then the speakers alone are the whole answer.
    session["heard"]["parts"] = session["heard"]["parts"][:1]
    test.checkbox(key="live_microphone").uncheck().run()
    _button(test, "live_check").click().run()
    assert session["checks"][-1] is False
    assert test.success and not test.warning


def test_a_test_of_the_sound_that_fails_says_why(session):
    session["heard"] = {"status": "failed", "message": "No output device."}
    test = _run()

    _button(test, "live_check").click().run()

    assert test.error[0].value == "No output device."
    assert not test.exception
