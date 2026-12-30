"""Headless checks of the Live tab (no browser, no network, no live session)."""

import json

import pytest
from streamlit.testing.v1 import AppTest

import ask
import config
import db
import live
import live_window

# The page opens its database before it draws anything: what every live
# transcript starts with is kept there, and set in the Live tab's own Settings
# box (since the evening of 2026-12-06; the Settings tab had them before).
_SCRIPT = """
import streamlit as st
import app
import db

db.init_db()
(tab,) = st.tabs(["Live"])
with tab:
    app.render_live_tab(st.session_state.get("locked", False))
"""
# A page's first run in a process imports the app: 3 to 4 seconds on a laptop
# on battery, which is past the 3 seconds a test page waits by default.
_TIMEOUT = 30

_TEXT = "(0:01) Dobro veče.\n\n(0:07) Can you do ten percent off?\n\n"
_FILE = "C:/data/live/live 2026-12-04 23-30-00.txt"


def _status(state: str, **changes) -> dict:
    return {
        "state": state,
        "pid": 4242,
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
    # The pauses asked of the running session, and the test of the sound: what
    # it found ("heard"), whether it is still listening, and what it says
    # meanwhile ("progress").
    world["changes"] = []
    world["heard"] = None
    world["listening"] = False
    world["progress"] = None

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

    def change(seconds: float) -> bool:
        if world["running"]:
            world["changes"].append(seconds)
        return world["running"]

    monkeypatch.setattr(live, "pause_asked", lambda: world["paused"])
    monkeypatch.setattr(live, "request_pause", pause(True))
    monkeypatch.setattr(live, "request_resume", pause(False))
    monkeypatch.setattr(live, "request_paragraph_pause", change)

    def stop():
        world["stopped"] += 1
        world["running"] = False
        world["status"] = _status(live.STATE_STOPPED)
        return True

    monkeypatch.setattr(live, "is_running", lambda: world["running"])
    monkeypatch.setattr(live, "read_status", lambda: world["status"])
    monkeypatch.setattr(live, "read_text", lambda path: world["text"] if path else "")

    def start_check(microphone):
        world["checks"].append(microphone)
        return world.get("no_check")

    def check_answer():
        return None if world["listening"] else world["heard"]

    # The sessions whose small window the tab asked back.
    world["shown"] = []

    def show(session: int) -> bool:
        world["shown"].append(session)
        return not world.get("no_window")

    monkeypatch.setattr(live_window, "show", show)
    monkeypatch.setattr(live, "start_process", start)
    monkeypatch.setattr(live, "stop_and_wait", stop)
    monkeypatch.setattr(live, "start_check", start_check)
    monkeypatch.setattr(live, "check_answer", check_answer)
    monkeypatch.setattr(live, "read_check", lambda: world["progress"])
    return world


def _run(**state: object) -> AppTest:
    test = AppTest.from_string(_SCRIPT, default_timeout=_TIMEOUT)
    for key, value in state.items():
        test.session_state[key] = value
    return test.run()


def _button(test: AppTest, key: str):
    return next(button for button in test.button if button.key == key)


def _settings(test: AppTest):
    """The Live tab's Settings box, where every live setting but the pause is."""
    # With an icon, a test page counts an expander among the "status" boxes.
    return next(box for box in test.status if box.label == "Settings")


def _tab(test: AppTest):
    """The Live tab of the tests' page."""
    return test.tabs[0]


def _texts(test: AppTest) -> str:
    """What the page says in words: its texts, and the lines that fold a part away."""
    said = [str(element.value) for element in [*test.markdown, *test.caption]]
    return "\n".join(said + [fold.label for fold in test.expander])


# No Mark among them: that is in the small window, which is what is in sight
# during a call (the owner, 2026-12-06). The last one brings that window back.
_RUNNING_BUTTONS = ["live_stop", "live_pause", "live_show_window"]


def _start(test: AppTest) -> AppTest:
    """Press Start, and draw the page once more, as its next second does.

    Start draws the page anew from its middle. This test page keeps what the
    interrupted run had drawn wherever the new run puts a box in a box's
    place (the row of buttons where the start form was); a browser does
    not. The next run shows the page as a browser has it.
    """
    _button(test, "live_start").click().run()
    return test.run()


def _components(test: AppTest, name: str) -> list:
    """What each of the page's own components of that name was given to show."""
    return [
        json.loads(component.proto.json)
        for component in test.get("bidi_component")
        if component.proto.component_name == name
    ]


def _copy_all(test: AppTest) -> list[str]:
    """What each "Copy all" button on the page would put on the clipboard."""
    return _components(test, "live_copy_all")


def _meters(test: AppTest) -> list[dict]:
    """The bars for how loud each side is, as each meter on the page has them."""
    return _components(test, "live_levels")


def test_before_any_session_the_tab_offers_start_and_says_what_it_costs(session):
    test = _run()

    assert not _button(test, "live_start").disabled
    assert "per hour of speech" in _texts(test)
    assert "silence is not sent" in _texts(test)
    # Nothing to ask about yet, and nothing was started by drawing the tab.
    assert not test.chat_input
    assert session["started"] == []
    assert not test.exception


def test_start_passes_the_settings_and_the_running_session_is_shown(
    session, monkeypatch
):
    # Until the names' field in Settings is changed, they are those of `.env`.
    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan, Teams")
    config.get_settings.cache_clear()
    test = _run()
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


def test_a_running_session_says_what_it_started_with_and_what_can_be_changed(session):
    """Changed in the middle of a session, the language and the delay did nothing."""
    session.update(running=True, text=_TEXT)
    session["status"] = _status(
        live.STATE_RUNNING, delay="xhigh", who=True, paragraph_pause=2.5
    )

    said = _texts(_run())

    assert (
        "Languages: sr, en · a paragraph ends after 2.5 s of quiet · the model's "
        "delay: xhigh · who speaks is marked. The pause can be changed under "
        "**Settings** above while it listens; the rest is what the session started "
        "with, and a change there holds from the next Start."
    ) in said


def test_the_pause_can_be_changed_while_a_session_listens(session):
    """Sentences that come out as paragraphs of their own are seen only then."""
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()
    # In the Settings box, which stands over the running session too.
    box = _settings(test).number_input(key="live_pause_box")
    assert (box.value, box.min, box.max, box.step) == (1.0, 0.5, 5.0, 0.5)

    box.set_value(2.5).run()

    # Asked of the session that runs, and kept for the next one.
    assert session["changes"] == [2.5]
    assert db.get_preferences() == {"live_paragraph_pause": "2.5"}
    assert [button.key for button in test.button] == _RUNNING_BUTTONS
    assert not test.exception


def test_a_running_session_shows_how_loud_each_side_is(session):
    session.update(running=True, text=_TEXT)
    session["status"] = _status(
        live.STATE_RUNNING, levels={"speakers": -20.0, "microphone": -50.0}
    )

    test = _run()

    assert _meters(test) == [
        {
            "bars": [
                {"name": "Speakers", "share": 0.8, "loud": True},
                # Too quiet to count as speech: a little of the bar, in grey.
                {"name": "Microphone", "share": 0.2, "loud": False},
            ],
            "note": "",
        }
    ]
    meter = next(
        component
        for component in test.get("bidi_component")
        if component.proto.component_name == "live_levels"
    )
    # The bars are built only when the devices change, and moved otherwise:
    # that is what lets them glide (seen in a browser; here only that the
    # script still says so).
    assert "if (meter.dataset.names !== names) {" in meter.proto.js_content
    assert "transition: width" in meter.proto.css_content

    # No sound at all from one side, and a session without a microphone.
    session["status"] = _status(
        live.STATE_RUNNING, levels={"speakers": None, "microphone": -20.0}
    )
    test.run()
    assert _meters(test)[0]["bars"][0] == {
        "name": "Speakers",
        "share": 0.0,
        "loud": False,
    }
    session["status"] = _status(live.STATE_RUNNING, levels={"speakers": -20.0})
    test.run()
    assert [bar["name"] for bar in _meters(test)[0]["bars"]] == ["Speakers"]
    assert not test.exception


def test_no_levels_are_shown_while_nothing_is_heard(session):
    levels = {"speakers": -20.0, "microphone": -20.0}
    # A session of a version before the levels says nothing about them.
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    assert _meters(_run()) == []
    # Paused: nothing is heard, whatever the last status still says.
    session["status"] = _status(live.STATE_RUNNING, levels=levels)
    session["paused"] = True
    assert _meters(_run()) == []
    session["paused"] = False
    session["status"] = _status(live.STATE_STARTING, levels=None)
    assert _meters(_run()) == []


def test_a_session_can_be_paused_and_goes_on_from_the_tab(session):
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()

    _button(test, "live_pause").click().run()

    assert session["paused"]
    assert [button.key for button in test.button] == [
        "live_stop",
        "live_resume",
        "live_show_window",
    ]
    assert "nothing is heard or transcribed until **Resume**" in test.warning[0].value
    assert "Paused · started 2026-12-04 23:30:00" in _texts(test)
    # The text so far stays where it was.
    assert test.code[0].value == _TEXT.rstrip()

    _button(test, "live_resume").click().run()

    assert not session["paused"]
    assert [button.key for button in test.button] == _RUNNING_BUTTONS
    assert not test.warning and not test.exception


def test_the_small_window_is_brought_back_from_the_tab(session):
    """The owner, 2026-12-28: after ✕ "I practically lose that window and can
    never use it again", short of stopping the session and starting anew."""
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()

    _button(test, "live_show_window").click().run()

    # The window of the session that runs, by the process its status names.
    assert session["shown"] == [4242]
    assert not test.warning and not test.exception

    # One that cannot be opened is said once; the session goes on.
    session["no_window"] = True
    _button(test, "live_show_window").click().run()
    assert "could not be opened" in test.warning[0].value
    assert session["running"] and not session["stopped"]
    test.run()
    assert not test.warning


def test_a_pause_made_elsewhere_shows_on_the_tab(session):
    """The small window and `live --pause` pause the same session."""
    session.update(running=True, status=_status(live.STATE_RUNNING), text=_TEXT)
    test = _run()
    session["paused"] = True

    test.run()

    assert "live_resume" in [button.key for button in test.button]


def test_the_tab_says_what_is_set_and_where_to_change_it(session):
    test = _run()

    said = _texts(test)
    assert (
        "Languages: any · a paragraph ends after 1 s of quiet · the model's delay: "
        "low · who speaks is marked (Me / Them). To change these, open **Settings** "
        "above."
    ) in said
    # Every setting has one place, the box: the pause and the microphone too
    # (the owner, 2026-12-06 evening: "move this up into the settings").
    box = _settings(test)
    outside = [
        widget.key
        for kind in ("text_input", "number_input", "selectbox", "checkbox")
        for widget in getattr(_tab(test), kind)
        if widget.key not in [inner.key for inner in getattr(box, kind)]
    ]
    assert outside == []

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


def test_the_names_field_shows_what_is_sent_and_keeps_what_is_typed(
    session, monkeypatch
):
    """The owner, 2026-12-08: "put the names field back in Settings" (it was
    hidden on 2026-12-06, and the names of `.env` went out unseen)."""
    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan,Teams")
    config.get_settings.cache_clear()
    test = _run()

    field = _settings(test).text_area(key="live_keywords")
    assert field.label == "Names and terms to recognise"
    # What `.env` names, until it is changed here; nothing is stored by looking.
    assert field.value == "Smart Scan, Teams"
    assert db.get_preferences() == {}
    assert "· 2 names and terms." in _texts(test)

    field.set_value("Contoso;Skopje\nteams, Skopje").run()

    # Kept tidy, each name once, and the field shows it so.
    assert db.get_preferences() == {"live_keywords": "Contoso, Skopje, teams"}
    again = _run()
    kept = _settings(again).text_area(key="live_keywords")
    assert kept.value == "Contoso, Skopje, teams"
    assert "· 3 names and terms." in _texts(again)

    _button(again, "live_start").click().run()

    assert session["started"][0][2] == ("Contoso", "Skopje", "teams")
    assert not again.exception


def test_an_emptied_names_field_means_no_names_and_is_kept(session, monkeypatch):
    monkeypatch.setenv("LIVE_KEYWORDS", "Smart Scan")
    config.get_settings.cache_clear()
    test = _run()
    assert "· 1 name or term." in _texts(test)
    _settings(test).text_area(key="live_keywords").set_value("").run()

    assert db.get_preferences() == {"live_keywords": ""}
    again = _run()
    assert _settings(again).text_area(key="live_keywords").value == ""
    assert "name or term" not in _texts(again)
    assert "names and terms" not in _texts(again)

    _button(again, "live_start").click().run()

    # An empty tuple: `live.start_process` turns it into --no-keywords.
    assert session["started"][0][2] == ()
    assert not again.exception


def test_the_live_settings_are_one_box_on_the_tab_closed_until_opened(session):
    """The owner, 2026-12-06 evening: "a folding box called Settings on the
    Live tab, where I set everything and close it"."""
    test = _run()

    box = _settings(test)
    assert box.proto.icon == ":material/tune:"
    assert not box.proto.expanded
    # First on the tab, under its heading: above the start form.
    assert list(_tab(test).children.values())[1].label == "Settings"
    assert [widget.key for widget in [*box.text_input, *box.selectbox]] == [
        "live_languages",
        "live_window_hotkey_box",
        "live_delay",
    ]
    assert [field.key for field in box.text_area] == ["live_keywords"]
    assert [field.key for field in box.number_input] == [
        "live_pause_box",
        "live_quiet_box",
    ]
    assert [widget.key for widget in box.checkbox] == [
        "live_microphone",
        "live_who_box",
        "live_window_box",
        "live_window_stay_box",
        "live_window_mark_box",
        "live_window_private_box",
    ]
    # One short line over Start (the owner: the three sentences were too much).
    assert (
        "Writes down a call as it happens, from the speakers and the microphone."
        in [line.value for line in _tab(test).markdown]
    )
    box.checkbox(key="live_microphone").uncheck().run()

    _start(test)

    # The box stays over the running session, with the pause in it.
    assert session["started"][0][3] is False
    assert _settings(test).number_input(key="live_pause_box").value == 1.0
    assert not _settings(test).checkbox(key="live_microphone").value
    assert "change there holds from the next Start" in _texts(test)
    assert not test.exception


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
    test.checkbox(key="live_microphone").uncheck()
    session["text"] = _TEXT
    _start(test)
    nano = config.ANSWER_MODELS[1]
    test.selectbox(key="live_answer_model").set_value(nano).run()

    _button(test, "live_stop").click().run()

    assert test.selectbox(key="live_answer_model").value == nano
    assert not test.checkbox(key="live_microphone").value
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


def test_the_pause_that_ends_a_paragraph_is_set_on_the_tab_and_kept(
    session, monkeypatch
):
    """A speaker who stops to think got a paragraph for every half sentence."""
    monkeypatch.setenv("LIVE_PARAGRAPH_PAUSE", "1.5")
    config.get_settings.cache_clear()
    test = _run()
    box = _tab(test).number_input(key="live_pause_box")
    assert (box.value, box.min, box.max, box.step) == (1.5, 0.5, 5.0, 0.5)

    box.set_value(2.5).run()

    assert db.get_preferences() == {"live_paragraph_pause": "2.5"}
    # Nothing runs: there is no session to ask.
    assert session["changes"] == []
    # Another visit: a new browser session.
    again = _run()
    assert _tab(again).number_input(key="live_pause_box").value == 2.5

    _start(again)

    assert session["pauses"] == [2.5]
    # The same field stands beside the session that runs, with the same value.
    assert again.number_input(key="live_pause_box").value == 2.5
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


def test_mark_in_the_small_window_is_off_until_settings_switches_it_on(session):
    """The owner, 2026-12-06: "give me an option in Settings to switch this off",
    then "this should be unticked by default"."""
    test = _run()
    switch = _settings(test).checkbox(key="live_window_mark_box")
    assert switch.label == "Mark button in the small window"
    assert not switch.value
    assert db.get_preferences() == {}

    switch.check().run()

    assert db.get_preferences() == {"live_window_mark": "on"}
    assert live.chosen_settings().window_mark
    # Another visit: a new browser session.
    again = _run()
    assert _settings(again).checkbox(key="live_window_mark_box").value
    _settings(again).checkbox(key="live_window_mark_box").uncheck().run()
    assert db.get_preferences() == {"live_window_mark": "off"}
    assert not live.chosen_settings().window_mark
    assert not again.exception


def test_the_window_can_be_let_into_screenshots_in_settings(session):
    """The owner, 2026-12-07: a screenshot does not catch the small window. It
    is left out on purpose, and there is a switch for taking a picture of it."""
    test = _run()
    switch = _settings(test).checkbox(key="live_window_private_box")
    assert switch.label == (
        "Keep the small window out of screenshots and screen sharing"
    )
    assert switch.value
    assert db.get_preferences() == {}

    switch.uncheck().run()

    assert db.get_preferences() == {"live_window_private": "off"}
    assert not live.chosen_settings().window_private
    again = _run()
    assert not _settings(again).checkbox(key="live_window_private_box").value
    _settings(again).checkbox(key="live_window_private_box").check().run()
    assert db.get_preferences() == {"live_window_private": "on"}
    assert live.chosen_settings().window_private
    assert not again.exception

    # Switched from the small window's own menu since (the owner, 2026-12-07
    # 23:50: "some options from the settings directly here from the menu"):
    # the page that is open shows what is kept, at its next draw.
    db.set_preference(live.PREFERENCE_WINDOW_PRIVATE, live.WINDOW_OFF)
    db.set_preference(live.PREFERENCE_WINDOW_MARK, live.WINDOW_ON)
    again.run()
    assert not _settings(again).checkbox(key="live_window_private_box").value
    assert _settings(again).checkbox(key="live_window_mark_box").value
    assert not again.exception


def test_the_shortcut_of_the_small_window_is_set_in_settings(session):
    """The owner, 2026-12-07: a shortcut that hides the window and shows it."""
    test = _run()
    field = _settings(test).text_input(key="live_window_hotkey_box")
    assert field.label == "Shortcut that hides and shows the small window"
    # The app's own until another is typed; nothing is stored for that.
    assert field.value == "Ctrl+Shift+Space"
    assert db.get_preferences() == {}

    field.set_value(" alt + f9 ").run()

    # Stored and shown as the app writes one.
    assert db.get_preferences() == {"live_window_hotkey": "Alt+F9"}
    assert _settings(test).text_input(key="live_window_hotkey_box").value == "Alt+F9"
    assert live.chosen_settings().window_hotkey == "Alt+F9"

    # What is no shortcut is not stored, and the box says so.
    _settings(test).text_input(key="live_window_hotkey_box").set_value("a").run()
    assert db.get_preferences() == {"live_window_hotkey": "Alt+F9"}
    said = _settings(test).error[0].value
    assert "Not a shortcut the app takes: a. It was not saved." in said

    # Emptied: no shortcut at all, kept as that.
    _settings(test).text_input(key="live_window_hotkey_box").set_value("").run()
    assert db.get_preferences() == {"live_window_hotkey": ""}
    assert live.chosen_settings().window_hotkey == ""
    assert not _settings(test).error
    again = _run()
    assert _settings(again).text_input(key="live_window_hotkey_box").value == ""
    assert not test.exception
    assert not again.exception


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
    # Its answer was there at the page's first look: no bars are left.
    assert _meters(test) == []
    # A line a device.
    assert [box.value for box in test.success] == [arrives, hears]
    levels = _texts(test)
    assert "Speakers: 3.2 s of sound, -21.5 dBFS at its loudest" in levels
    assert "Microphone: 3.2 s of sound, -21.5 dBFS at its loudest" in levels
    # Nothing was started by it, and the answer stays through the next click.
    assert session["started"] == []
    test.number_input(key="live_pause_box").set_value(2.0).run()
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

    # One that could not even be started: said at once, and nothing is waited for.
    session["no_check"] = "The sound check could not be started."
    _button(test, "live_check").click().run()
    assert test.error[0].value == "The sound check could not be started."
    assert not _button(test, "live_check").disabled


def test_while_the_sound_is_tested_the_bars_move_and_the_seconds_count_down(session):
    """Five silent seconds and then one answer read as "the test does not work"."""
    arrives = "The speakers' sound arrives."
    session["listening"] = True
    test = _run()

    _button(test, "live_check").click().run()

    # The devices are being opened (about two seconds): nothing is heard yet,
    # so nothing is asked for and nothing counts down.
    opening = "Opening the speakers and the microphone…"
    assert _meters(test) == [{"bars": [], "note": opening}]
    waiting = "Listening: play something, and say something…"
    # Neither a session nor another test is started meanwhile.
    assert _button(test, "live_start").disabled
    assert _button(test, "live_check").disabled

    session["progress"] = {
        "left": 3.2,
        "levels": {"speakers": None, "microphone": -20.0},
    }
    test.run()

    assert _meters(test) == [
        {
            "bars": [
                {"name": "Speakers", "share": 0.0, "loud": False},
                {"name": "Microphone", "share": 0.8, "loud": True},
            ],
            "note": f"{waiting} 4 s",
        }
    ]
    session["progress"] = {"left": 0.0, "levels": {"speakers": -20.0}}
    test.run()
    assert _meters(test)[0]["note"] == f"{waiting} 0 s"
    assert not test.success and not test.exception

    # Its answer takes the bars' place, and the buttons are back.
    session["listening"] = False
    session["heard"] = {
        "status": "checked",
        "speakers": _side(True, "Headphones"),
        "microphone": None,
        "parts": [_part("speakers", live.CHECK_OK, arrives)],
        "message": arrives,
    }
    test.run()

    assert _meters(test) == []
    assert [box.value for box in test.success] == [arrives]
    assert not _button(test, "live_start").disabled
    assert not _button(test, "live_check").disabled
    assert session["checks"] == [True]

    # Tested once more: while that one listens, the answer before it is not
    # shown as if it were this one's.
    session.update(listening=True, progress=None)
    _button(test, "live_check").click().run()
    assert not test.success
    assert [meter["note"] for meter in _meters(test)] == [opening]


def test_the_window_with_start_is_asked_for_from_the_tab_while_nothing_runs(session):
    """The owner, 2026-12-29: the small window stands with the app as a row
    with Start; whoever hid or closed it gets it back from the tab."""
    test = _run()
    assert not session["running"]

    _button(test, "live_show_window_idle").click().run()

    # No session: the window that stands with the app.
    assert session["shown"] == [None]
    assert not test.warning

    session["no_window"] = True
    _button(test, "live_show_window_idle").click().run()
    assert "could not be opened" in test.warning[0].value


def test_the_window_with_start_is_switched_in_settings(session, monkeypatch):
    stood = []
    monkeypatch.setattr(live_window, "stand", lambda: stood.append(True) or True)
    test = _run()
    box = next(
        box for box in _settings(test).checkbox if box.key == "live_window_stay_box"
    )
    # On until it is switched off.
    assert box.value is True

    box.uncheck().run()
    assert db.get_preferences()[live.PREFERENCE_WINDOW_STAY] == live.WINDOW_OFF
    assert not live.chosen_settings().window_stay and stood == []

    # Switched on, it comes up at once: the app has started already.
    box = next(
        box for box in _settings(test).checkbox if box.key == "live_window_stay_box"
    )
    box.check().run()
    assert db.get_preferences()[live.PREFERENCE_WINDOW_STAY] == live.WINDOW_ON
    assert stood == [True]
