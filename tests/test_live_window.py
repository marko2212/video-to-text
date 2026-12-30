"""The small window of a live transcript: what it shows, and how it is started.

The window itself needs a screen; these look at what it would show for a
session's status, where it would stand, and the process it is started as.
"""

import dataclasses
import os
import sys

import pytest

import config
import live
import live_window
from live_window import View


def _status(state: str = live.STATE_RUNNING, **changes) -> dict:
    return {
        "state": state,
        "pid": 4242,
        "connected": True,
        "transcript": "C:/data/live/live 2026-12-05 22-00-00.txt",
        "seconds": 754.2,
        "seconds_sent": 400.0,
        "paragraphs": 12,
        "cost_usd": 0.1133,
        "last": "(12:20) Them: Can you do ten percent off?",
        "tail": "",
        "quiet_seconds": 14,
        "quiet_stop_minutes": 10.0,
        "message": "",
        **changes,
    }


def test_a_listening_session_shows_how_long_and_the_newest_words():
    shown = live_window.view(_status(), running=True)

    assert shown == View(
        live_window.TONE_LISTENING,
        "Listening · 12:34",
        "(12:20) Them: Can you do ten percent off?",
        live_window.BUTTON_STOP,
        controls=(
            live_window.BUTTON_PAUSE,
            live_window.BUTTON_MARK,
            live_window.BUTTON_COPY,
            live_window.BUTTON_OPEN,
        ),
    )
    assert not shown.over


def test_a_paused_session_says_so_and_offers_to_go_on():
    shown = live_window.view(_status(paused=True), running=True)

    assert shown == View(
        live_window.TONE_PAUSED,
        "Paused · 12:34",
        "Nothing is heard until Resume.",
        live_window.BUTTON_STOP,
        controls=(
            live_window.BUTTON_RESUME,
            live_window.BUTTON_MARK,
            live_window.BUTTON_COPY,
            live_window.BUTTON_OPEN,
        ),
    )
    # A pause is quiet like any other: the window says when it ends by itself.
    ending = live_window.view(_status(paused=True, quiet_seconds=560), True)
    assert ending.tone == live_window.TONE_PAUSED
    assert ending.line == "Nothing is heard. Stops by itself in 40 s."


def test_the_small_buttons_follow_what_can_be_done():
    connecting = live_window.view(_status(live.STATE_STARTING), True)
    away = live_window.view(_status(connected=False), True)
    over = live_window.view(_status(live.STATE_STOPPED), False)
    failed = live_window.view(_status(live.STATE_FAILED), False)
    nothing_said = live_window.view(_status(live.STATE_STOPPED, transcript=""), False)

    assert connecting.controls == ()
    # A pause, a mark and a copy do not need the connection.
    assert live_window.BUTTON_PAUSE in away.controls
    # After the end only the text is left: to take, and to read.
    text_only = (live_window.BUTTON_COPY, live_window.BUTTON_OPEN)
    assert over.controls == failed.controls == text_only
    assert nothing_said.controls == ()


def test_mark_is_a_small_button_only_while_settings_gives_it_one(monkeypatch):
    """The owner, 2026-12-06: "give me an option in Settings to switch this off"."""
    import db

    assert list(live_window.small_buttons(True)) == [
        live_window.BUTTON_PAUSE,
        live_window.BUTTON_MARK,
        live_window.BUTTON_COPY,
        live_window.BUTTON_OPEN,
    ]
    assert list(live_window.small_buttons(False)) == [
        live_window.BUTTON_PAUSE,
        live_window.BUTTON_COPY,
        live_window.BUTTON_OPEN,
    ]
    db.init_db()
    assert not live_window.has_mark()
    db.set_preference(live.PREFERENCE_WINDOW_MARK, live.WINDOW_ON)
    assert live_window.has_mark()

    # A choice that cannot be read leaves the window as when nothing was
    # chosen: without Mark.
    def unreadable():
        raise OSError("the history database is locked")

    monkeypatch.setattr(live, "chosen_settings", unreadable)
    assert not live_window.has_mark()


def test_the_whole_transcript_can_be_opened_for_as_long_as_there_is_a_file():
    """The owner, 2026-12-07: "a button that opens it, to see who said what and
    when and to select that text, without going back to the browser"."""
    listening = live_window.view(_status(), True)
    paused = live_window.view(_status(paused=True), True)
    over = live_window.view(_status(live.STATE_STOPPED), False)
    connecting = live_window.view(_status(live.STATE_STARTING), True)

    assert live_window.BUTTON_OPEN in listening.controls
    assert live_window.BUTTON_OPEN in paused.controls
    assert live_window.BUTTON_OPEN in over.controls
    assert live_window.BUTTON_OPEN not in connecting.controls
    # The button carries an arrow and no word (the owner, 2026-12-28: with
    # "Transcript" on it, it "takes room"), and is the widest of the signs
    # (2026-12-29: "enlarge the button that folds the transcript"), still
    # narrower than it was with the word; Copy all has room for what it says
    # while a part is selected.
    widths = live_window.small_buttons(False)
    assert widths[live_window.BUTTON_PAUSE] < widths[live_window.BUTTON_OPEN] < 12
    assert widths[live_window.BUTTON_COPY] >= len(live_window.BUTTON_COPY_PART)


def test_the_opened_transcript_colours_the_times_and_the_sides():
    text = (
        "(0:05) Me: Good morning.\n\n"
        "(1:02:10) Them: Morning. Shall we start?\n\n"
        "📌 (1:02:30) Marked.\n\n"
        "(1:03:00) Both: Yes.\n\n"
        "(1:04:00) No side known (0:10) in here."
    )

    stretches = live_window.styled(text)

    assert "".join(stretch for stretch, _ in stretches) == text
    assert [pair for pair in stretches if pair[1]] == [
        ("(0:05)", live_window.STYLE_TIME),
        ("Me:", config.LIVE_WHO_ME),
        ("(1:02:10)", live_window.STYLE_TIME),
        ("Them:", config.LIVE_WHO_THEM),
        ("(1:03:00)", live_window.STYLE_TIME),
        ("Both:", config.LIVE_WHO_BOTH),
        ("(1:04:00)", live_window.STYLE_TIME),
    ]
    # More of a paragraph, as the file gets it: nothing in it is a beginning.
    more = " and Them: said (0:12) so."
    assert live_window.styled(more) == [(more, "")]
    assert live_window.styled("") == []


def test_only_what_is_new_is_added_to_the_opened_transcript():
    shown = "(0:05) Me: Good morning."

    assert live_window.grown(shown, shown) == ""
    assert live_window.grown(shown, f"{shown} How are you?") == " How are you?"
    assert live_window.grown("", shown) == shown
    # Another session's file: everything is shown anew.
    assert live_window.grown(shown, "(0:01) Them: Hello.") is None


def test_the_window_is_left_out_of_captures_until_settings_lets_it_in(monkeypatch):
    """The owner, 2026-12-07: a screenshot does not catch the window. That is on
    purpose, and can be switched off to take a picture of it."""
    import db

    db.init_db()
    assert live_window.is_private()
    db.set_preference(live.PREFERENCE_WINDOW_PRIVATE, live.WINDOW_OFF)
    assert not live_window.is_private()
    db.set_preference(live.PREFERENCE_WINDOW_PRIVATE, live.WINDOW_ON)
    assert live_window.is_private()

    # A choice that cannot be read: the words of a meeting stay out of sight.
    def unreadable():
        raise OSError("the history database is locked")

    monkeypatch.setattr(live, "chosen_settings", unreadable)
    assert live_window.is_private()


def test_the_window_has_the_shortcut_that_settings_holds(monkeypatch):
    import db
    import hotkey

    db.init_db()
    own = hotkey.parse(config.LIVE_WINDOW_HOTKEY)
    assert own is not None
    assert live_window.shortcut() == own
    db.set_preference(live.PREFERENCE_WINDOW_HOTKEY, "Alt+F9")
    assert live_window.shortcut() == hotkey.Hotkey(hotkey.MODIFIER_ALT, 0x78, "Alt+F9")
    db.set_preference(live.PREFERENCE_WINDOW_HOTKEY, "")
    assert live_window.shortcut() is None

    def unreadable():
        raise OSError("the history database is locked")

    monkeypatch.setattr(live, "chosen_settings", unreadable)
    assert live_window.shortcut() is None


def test_a_shortcut_counts_its_presses_and_asks_nothing_of_windows_until_started():
    import hotkey

    waiting = live_window.Shortcut(hotkey.parse("ctrl+shift+space"))

    assert not waiting.registered
    assert waiting.pressed() == 0
    for _ in range(3):
        waiting._presses.put(1)
    assert waiting.pressed() == 3
    assert waiting.pressed() == 0
    # Stopping one that never started asks nothing of Windows either.
    waiting.stop()


def test_a_shortcut_is_not_registered_where_there_is_no_windows(monkeypatch):
    import hotkey

    monkeypatch.setattr(live_window.sys, "platform", "linux")
    waiting = live_window.Shortcut(hotkey.parse("ctrl+shift+space"))

    assert waiting.start() is False
    assert not waiting.registered


def test_a_listening_session_shows_how_loud_each_side_is():
    loud, faint = -20.0, -50.0
    heard = _status(levels={"speakers": loud, "microphone": None})
    both = _status(levels={"speakers": faint, "microphone": loud})

    # Named as the transcript names the sides; an empty bar for no sound at all.
    assert live_window.view(heard, True).levels == (
        ("Them", live.level_share(loud), True),
        ("Me", 0.0, False),
    )
    # Sound too quiet to count as speech fills its bar a little, and is not speech.
    them, me = live_window.view(both, True).levels
    assert 0.0 < them[1] < me[1] and (them[2], me[2]) == (False, True)
    # One bar for a session without a microphone, one for a recording.
    assert [
        bar[0]
        for bar in live_window.view(_status(levels={"speakers": loud}), True).levels
    ] == ["Them"]
    assert [
        bar[0]
        for bar in live_window.view(_status(levels={"recording": loud}), True).levels
    ] == ["Sound"]
    # Still shown while the connection is away or the session is about to end:
    # the sound arrives all the same.
    assert live_window.view(
        _status(levels={"speakers": loud}, connected=False), True
    ).levels
    assert live_window.view(
        _status(levels={"speakers": loud}, quiet_seconds=560), True
    ).levels


def test_no_levels_are_shown_while_nothing_is_heard():
    levels = {"speakers": -20.0, "microphone": -20.0}

    # A session of a version before the levels says nothing about them.
    assert live_window.view(_status(), True).levels == ()
    assert live_window.view(_status(levels=None), True).levels == ()
    assert live_window.view(_status(levels=levels, paused=True), True).levels == ()
    assert (
        live_window.view(_status(live.STATE_STARTING, levels=levels), True).levels == ()
    )
    assert (
        live_window.view(_status(live.STATE_STOPPED, levels=levels), False).levels == ()
    )


def test_the_words_still_being_spoken_come_before_the_last_paragraph():
    speaking = _status(tail="  and what about\nthe delivery date ")

    assert live_window.view(speaking, True).line == "and what about the delivery date"


def test_long_speech_is_shown_by_its_end():
    words = " ".join(f"word{number}" for number in range(40))

    line = live_window.view(_status(tail=words), True).line

    assert line.startswith("…") and line.endswith("word39")
    assert len(line) <= config.LIVE_WINDOW_WORDS + 1


def test_before_the_first_word_the_window_says_so():
    silent = _status(last="", paragraphs=0)

    assert live_window.view(silent, True).line == "Nothing has been said yet."


def test_a_session_that_is_connecting_says_so_and_can_be_stopped():
    shown = live_window.view(_status(live.STATE_STARTING, seconds=0.0), True)

    assert (shown.tone, shown.line) == (
        live_window.TONE_WAITING,
        "Connecting to OpenAI…",
    )
    assert shown.button == live_window.BUTTON_STOP
    # The status of the session before, read in the instant a new one took
    # the lock, is not shown as this one's.
    old = live_window.view(_status(live.STATE_STOPPED), running=True)
    assert old.tone == live_window.TONE_WAITING


def test_a_connection_that_is_away_is_a_warning():
    shown = live_window.view(_status(connected=False), True)

    assert shown.tone == live_window.TONE_WARNING
    assert "nothing is transcribed until it is back" in shown.line
    assert shown.title == "Listening · 12:34"


def test_the_window_warns_before_a_session_ends_for_lack_of_speech():
    limit = 10.0
    warns_at = (limit - config.LIVE_QUIET_WARNING_MINUTES) * 60

    calm = live_window.view(_status(quiet_seconds=warns_at - 1), True)
    assert calm.tone == live_window.TONE_LISTENING

    shown = live_window.view(_status(quiet_seconds=warns_at + 15), True)
    assert shown.tone == live_window.TONE_WARNING
    assert shown.line == "No speech for 8 min: stops by itself in 1 min."

    last = live_window.view(_status(quiet_seconds=limit * 60 - 20), True)
    assert last.line == "No speech for 9 min: stops by itself in 20 s."

    # Told never to end by itself: a long silence is only a long silence.
    never = _status(quiet_seconds=3000, quiet_stop_minutes=0.0)
    assert live_window.view(never, True).tone == live_window.TONE_LISTENING

    # A limit shorter than the warning warns from its half on, not at once.
    short = {"quiet_stop_minutes": 1.0}
    assert (
        live_window.view(_status(quiet_seconds=20, **short), True).tone
        == live_window.TONE_LISTENING
    )
    assert (
        live_window.view(_status(quiet_seconds=40, **short), True).tone
        == live_window.TONE_WARNING
    )


def test_a_session_that_was_told_to_stop_sums_up_and_goes():
    shown = live_window.view(_status(live.STATE_STOPPED), running=False)

    assert shown == View(
        live_window.TONE_ENDED,
        "Live transcript ended · 12:34",
        "12 paragraphs · ≈ $0.11",
        live_window.BUTTON_CLOSE,
        over=True,
        news=False,
        controls=(live_window.BUTTON_COPY, live_window.BUTTON_OPEN),
    )
    silent = _status(live.STATE_STOPPED, paragraphs=0, cost_usd=0.0)
    assert live_window.view(silent, False).line == "Nothing was said."


def test_a_session_that_ended_by_itself_stays_until_it_is_seen():
    why = "Stopped by itself: nothing was said for 10 minutes."

    shown = live_window.view(_status(live.STATE_STOPPED, message=why), False)

    assert shown.over and shown.news
    assert shown.line == f"{why} 12 paragraphs · ≈ $0.11"
    assert shown.button == live_window.BUTTON_CLOSE


def test_a_session_that_failed_or_was_ended_from_outside_says_so():
    failed = _status(live.STATE_FAILED, message="OpenAI credit exhausted.")

    shown = live_window.view(failed, False)

    assert (shown.tone, shown.title) == (
        live_window.TONE_FAILED,
        "Live transcript failed",
    )
    assert shown.line == "OpenAI credit exhausted." and shown.news

    # Its status still says "running", and nothing runs.
    killed = live_window.view(_status(), running=False)
    assert killed.tone == live_window.TONE_FAILED and killed.news
    assert "without saying how" in killed.line

    assert live_window.view(None, False).over


def test_the_window_goes_where_it_was_left_if_that_is_still_on_a_screen():
    size, work = (360, 70), (0, 0, 1920, 1040)
    one, two = (0, 0, 1920, 1080), (-1920, 0, 1920, 1080)
    corner = (
        1920 - 360 - config.LIVE_WINDOW_MARGIN,
        1040 - 70 - config.LIVE_WINDOW_MARGIN,
    )

    assert live_window.placed_at(None, size, work, one) == corner
    assert live_window.placed_at("300,200", size, work, one) == (300, 200)
    # On the second monitor, to the left of the main one.
    assert live_window.placed_at("-1500,40", size, work, two) == (-1500, 40)
    # That monitor has been unplugged since; or half of the window would
    # hang off the edge; or what is stored is not a place.
    for stored in ("-1500,40", "1700,200", "300,1050", "300", "here,there", ""):
        assert live_window.placed_at(stored, size, work, one) == corner


def test_a_window_knows_its_own_session_by_the_process_that_writes_the_status():
    assert live_window.belongs(_status(), 4242) is True
    # Another session has started since: this window's one is over.
    assert live_window.belongs(_status(pid=5151), 4242) is False
    # A status that could not be read for a moment says nothing either way,
    # so the sign that a session runs does not disappear over it.
    assert live_window.belongs({}, 4242) is None
    assert live_window.belongs(_status(), None) is False


def test_the_window_is_a_process_of_its_own_that_knows_its_session(monkeypatch):
    started = {}

    def popen(command, **options):
        started.update(command=command, **options)

    monkeypatch.setattr(live_window.subprocess, "Popen", popen)

    assert live_window.start()

    assert started["command"] == [
        sys.executable,
        str(config.BASE_DIR / "live_window.py"),
        str(os.getpid()),
    ]
    # Nothing of the session's own input or output is shared with it.
    assert started["stdin"] == started["stdout"] == live_window.subprocess.DEVNULL


def test_a_window_that_cannot_be_opened_does_not_stop_the_session(monkeypatch):
    def popen(command, **options):
        raise OSError("no such file")

    monkeypatch.setattr(live_window.subprocess, "Popen", popen)

    assert live_window.start() is False


def test_a_hidden_window_is_asked_back_and_a_missing_one_is_started(monkeypatch):
    """The owner, 2026-12-28: after ✕ "I practically lose that window and can
    never use it again", short of stopping the session; 2026-12-29: a "Show
    the small window" button on the Live tab."""
    started = []
    monkeypatch.setattr(
        live_window.subprocess,
        "Popen",
        lambda command, **options: started.append(command),
    )

    # No window of the session lives: one is started for that session.
    assert not live.window_is_up(4242)
    assert live_window.show(4242)
    assert [command[-1] for command in started] == ["4242"]
    assert not live.window_asked(4242)

    # One lives (it holds its file for as long as its process does): it is
    # asked, and nothing is started. Another session's window is another's.
    held = live.hold_window(4242)
    assert held is not None and live.hold_window(4242) is None
    assert live.window_is_up(4242) and not live.window_is_up(4243)
    assert live_window.show(4242)
    assert len(started) == 1
    assert not live.window_asked(4243)
    # Taken once, at the window's next look.
    assert live.window_asked(4242) and not live.window_asked(4242)

    # The window's own side: it says that it lives, and comes back on the
    # screen when asked while hidden; shown already, it stays as it is.
    held.close()
    shown = []
    window = object.__new__(live_window._Window)
    window._session, window._alive, window._hidden = 4242, None, True
    window._show = lambda: shown.append("shown")
    window._asked_back()
    assert live.window_is_up(4242) and shown == []
    live.request_window(4242)
    window._asked_back()
    assert shown == ["shown"]
    window._hidden = False
    live.request_window(4242)
    window._asked_back()
    assert shown == ["shown"] and not live.window_asked(4242)
    # Before it knows its session it holds nothing.
    stranger = object.__new__(live_window._Window)
    stranger._session, stranger._alive, stranger._hidden = None, None, True
    stranger._asked_back()
    assert stranger._alive is None
    window._alive.close()
    assert not live.window_is_up(4242)


def test_a_second_window_of_a_session_leaves_and_asks_the_first_to_show(monkeypatch):
    """A new window takes a few seconds to come up (3.4 s on the owner's work
    laptop), and a second press on the tab's button in that time starts a
    second process: there is to be one window all the same."""
    built = []
    monkeypatch.setattr(live_window, "_Window", lambda *given: built.append(given))
    held = live.hold_window(4242)

    assert live_window.main(["4242"]) == 0

    assert built == []
    assert live.window_asked(4242)
    held.close()


def test_a_new_session_clears_what_earlier_windows_left(monkeypatch, tmp_path):
    folder = config.get_settings().live_state_dir
    folder.mkdir(parents=True, exist_ok=True)
    stale = [
        folder / config.LIVE_WINDOW_LOCK_FILENAME.format(111),
        folder / config.LIVE_WINDOW_SHOW_FILENAME.format(111),
    ]
    own = folder / config.LIVE_WINDOW_SHOW_FILENAME.format(os.getpid())
    standing = folder / config.LIVE_WINDOW_SHOW_FILENAME.format(
        config.LIVE_WINDOW_STANDING
    )
    for path in (*stale, own, standing):
        path.write_text("", encoding="utf-8")

    class _Stopped(Exception):
        pass

    def no_runner(*args, **kwargs):
        raise _Stopped

    monkeypatch.setattr(live, "_Runner", no_runner)
    request = live.LiveRequest(
        api_key="test-key",
        source=config.LIVE_SOURCE_FILE,
        transcript=tmp_path / "live.txt",
    )
    with pytest.raises(_Stopped):
        live.run(request)

    assert not any(path.exists() for path in stale)
    # What was asked of this session's own window is not taken from it, nor
    # what was asked of the window that stands with the app.
    assert own.exists() and standing.exists()


def test_without_a_screen_the_window_leaves_quietly(monkeypatch):
    """CI has no display, and a server's Python may have no tkinter at all."""
    import builtins

    real_import = builtins.__import__

    def no_tkinter(name, *args, **kwargs):
        if name == "tkinter":
            raise ImportError("No module named 'tkinter'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_tkinter)

    assert live_window.main(["4242"]) == 0


class _Root:
    """A window that only notes where it is asked to stand."""

    def __init__(self, x=100, y=200, width=300, height=120):
        self.at = (x, y)
        self.size = (width, height)
        self.moves = []
        self.sizes = []

    def winfo_x(self):
        return self.at[0]

    def winfo_y(self):
        return self.at[1]

    def winfo_reqwidth(self):
        return self.size[0]

    def winfo_reqheight(self):
        return self.size[1]

    def update_idletasks(self):
        pass

    def geometry(self, place):
        size, _, at = place.partition("+")
        if size:
            self.sizes.append(tuple(int(part) for part in size.split("x")))
        if at:
            self.at = tuple(int(part) for part in at.split("+"))
            self.moves.append(self.at)


class _Press:
    def __init__(self, widget, x, y):
        self.widget, self.x_root, self.y_root = widget, x, y


class _NoMenu:
    box = None

    def hide(self):
        pass


def _bare_window(root, grips):
    window = object.__new__(live_window._Window)
    window._root = root
    window._grips = grips
    window._held = False
    window._grip = (0, 0)
    window._moved = (0, 0)
    window._size = None
    window._least = (0, 0)
    window._pull = None
    window._wide_by_hand = None
    window._at = root.at
    window._row_wide = root.size[0]
    window._menu = _NoMenu()
    return window


def test_a_drag_over_the_opened_text_does_not_move_the_window(monkeypatch):
    """The owner, 2026-12-07: "I cannot select the text. When I start to
    select, the whole window starts to move"."""
    import db

    kept = []
    monkeypatch.setattr(db, "set_preference", lambda key, value: kept.append(value))
    root, title, text = _Root(), object(), object()
    window = _bare_window(root, (root, title))

    # What is bound to the window hears of a press on the text as well.
    window._gripped(_Press(text, 150, 260))
    window._dragged(_Press(text, 190, 300))
    window._dropped(_Press(text, 190, 300))
    assert root.moves == []
    assert kept == []

    # By its title it moves as before, and the place is kept: its upper
    # right corner (the window is 300 wide), the one that stays when it grows.
    window._gripped(_Press(title, 150, 260))
    window._dragged(_Press(title, 190, 300))
    window._dropped(_Press(title, 190, 300))
    assert root.moves == [(140, 240)]
    assert kept == ["440,240"]

    # A press on the text after that is the text's again.
    window._gripped(_Press(text, 150, 260))
    window._dragged(_Press(text, 100, 100))
    assert root.moves == [(140, 240)]


def test_the_wider_opened_window_is_kept_on_the_screen(monkeypatch):
    """The owner, 2026-12-07: "the text can be much wider than this small window"."""
    monkeypatch.setattr(live_window, "_desktop", lambda root: (0, 0, 1000, 800))
    fits = _bare_window(_Root(100, 200, 700, 400), ())
    assert fits._stay_on_screen() == (0, 0)
    assert fits._root.moves == []

    # At the right edge it grows to the left, at the bottom upwards.
    edge = _bare_window(_Root(700, 600, 700, 400), ())
    assert edge._stay_on_screen() == (400, 200)
    assert edge._root.at == (300, 400)

    # Pulled larger than its parts ask for, it is that size that must fit.
    pulled = _bare_window(_Root(100, 200, 300, 120), ())
    pulled._size = (950, 500)
    assert pulled._stay_on_screen() == (50, 0)


def test_the_short_row_says_only_for_how_long_while_a_session_listens():
    """The owner, 2026-12-07: "the main menu very short", and the transcript
    only under its button."""
    listening = live_window.view(_status(tail="and what about"), True)
    paused = live_window.view(_status(paused=True), True)
    away = live_window.view(_status(connected=False), True)
    connecting = live_window.view(_status(live.STATE_STARTING), True)
    over = live_window.view(_status(live.STATE_STOPPED), False)

    clock = live.format_clock(_status()["seconds"])
    assert live_window.brief(listening) == clock
    assert live_window.brief(paused) == live_window.brief(away) == clock
    # Before it is up the title says what it is; after it is over, how it
    # ended, without "Live transcript" before it.
    # While it connects the row says a time too, so it is as wide as it will be
    # (the owner, 2026-12-29: for a moment the panel was wider, "I do not know
    # what for"); that it connects is said in the line under the row.
    assert live_window.brief(connecting) == "0:00"
    assert live_window.shows_line(connecting)
    assert live_window.brief(over) == f"Ended · {clock}"
    failed = live_window.view(_status(live.STATE_FAILED), False)
    assert live_window.brief(failed) == "Failed"

    # No line of newest words under the row; a line whenever something is
    # the matter, and while a stop that was asked for is on its way.
    assert not live_window.shows_line(listening)
    for told in (paused, away, connecting, over):
        assert live_window.shows_line(told)
    stopping = dataclasses.replace(listening, line="Finishing…", button="")
    assert live_window.shows_line(stopping)

    # Pause, Resume, Stop and the two arrows of the transcript are signs
    # there; the other buttons say their names.
    faces = [
        live_window.face(label)
        for label in (
            live_window.BUTTON_PAUSE,
            live_window.BUTTON_RESUME,
            live_window.BUTTON_STOP,
            live_window.BUTTON_OPEN,
            live_window.BUTTON_SHUT,
        )
    ]
    assert len(set(faces)) == 5 and all(len(sign) <= 2 for sign in faces)
    for label in (live_window.BUTTON_CLOSE, live_window.BUTTON_COPY, "Copied"):
        assert live_window.face(label) == label


def test_a_button_is_a_shape_with_smooth_round_corners():
    """The owner, 2026-12-07: "slightly rounded edges", as in Claude Code."""
    fill, around, edge = "#4c4c50", "#39393c", "#66666c"
    rows = live_window.rounded(40, 20, 6, fill, around, edge)

    assert (len(rows), {len(row) for row in rows}) == (20, {40})
    # What it stands on shows at the very corners, its own colour inside, a
    # line around it, and in between a mix of them: no steps.
    assert rows[0][0] == rows[0][-1] == rows[-1][0] == rows[-1][-1] == around
    assert rows[10][20] == rows[3][3] == fill
    assert rows[0][20] == rows[-1][20] == rows[10][0] == rows[10][-1] == edge
    assert len({shade for row in rows for shade in row}) > 3
    # The same on all four sides.
    assert rows == rows[::-1] == [row[::-1] for row in rows]
    # Without a line it is one colour to its edge.
    assert live_window.rounded(40, 20, 6, fill, around)[0][20] == fill


def test_the_opened_window_is_as_high_as_it_was_pulled_and_as_wide_as_its_row():
    """The owner, 2026-12-07: "I want to spread it and shrink it with the
    mouse"; 2026-12-28: it "should be as wide as these tools take, I want no
    empty room over that"."""
    natural, least, most = (420, 420), (420, 180), (1920, 1080)

    def sized(stored):
        return live_window.sized(stored, natural, least, most)

    assert sized(None) == sized("") == sized("wide,high") == natural
    # Of what was kept, the height comes back; the width is the row's.
    assert sized("1000,600") == (420, 600)
    assert sized("200,100") == least
    # A screen that has gone since: no higher than what is there now.
    assert sized("3000,2000") == (420, 1080)
    # As it was on 2026-12-28: "427,290" kept, and the window opened while
    # the row still said "Live transcript" and was 590 wide. It takes that
    # row's width, and follows the row when it gets narrower (`_refit`);
    # held to be a width pulled by hand, it had stayed 590 wide.
    assert live_window.sized("427,290", (590, 420), (590, 180), most) == (590, 290)


def test_pulling_an_edge_changes_the_size_and_keeps_it(monkeypatch):
    """The owner, 2026-12-07: "I want to spread it and shrink it with the mouse"."""
    import db

    kept = {}
    monkeypatch.setattr(db, "set_preference", kept.__setitem__)
    monkeypatch.setattr(live_window, "_desktop", lambda root: (0, 0, 1500, 900))
    root = _Root(100, 200)
    window = _bare_window(root, ())
    window._draw_line = lambda shown: None
    window._shown = None
    window._least = (380, 180)

    # Shut, there is nothing to pull.
    window._pull_begun(_Press(None, 900, 620), 1, 1)
    window._pulled(_Press(None, 950, 700))
    assert root.sizes == []

    # By the lower right corner both ways; by the lower edge only the height.
    # The upper left corner stays; the size is kept, and where the upper
    # right corner is now.
    window._size = (800, 420)
    window._pull_begun(_Press(None, 900, 620), 1, 1)
    window._pulled(_Press(None, 1000, 700))
    assert window._size == root.sizes[-1] == (900, 500)
    assert root.at == (100, 200)
    window._pull_done(None)
    assert kept == {
        live_window.PREFERENCE_SIZE: "900,500",
        live_window.PREFERENCE_CORNER: "1000,200",
    }
    # Wider than its row, it is that wide for the rest of the session.
    assert window._wide_by_hand == 900
    window._pull_begun(_Press(None, 500, 700), 0, 1)
    window._pulled(_Press(None, 900, 650))
    assert (window._size, root.at) == ((900, 450), (100, 200))

    # "From any corner, as in every Windows application" (the owner, 23:17).
    # By the left edge the right side stays: the window grows to the left.
    window._pull_begun(_Press(None, 100, 400), -1, 0)
    window._pulled(_Press(None, 60, 480))
    assert (window._size, root.at) == ((940, 450), (60, 200))
    # By the upper edge the lower side stays.
    window._pull_begun(_Press(None, 500, 200), 0, -1)
    window._pulled(_Press(None, 500, 150))
    assert (window._size, root.at) == ((940, 500), (60, 150))
    # By the upper left corner both; the place it was put in is kept too.
    window._pull_begun(_Press(None, 60, 150), -1, -1)
    window._pulled(_Press(None, 100, 250))
    assert (window._size, root.at) == ((900, 400), (100, 250))
    window._pull_done(None)
    assert kept == {
        live_window.PREFERENCE_SIZE: "900,400",
        live_window.PREFERENCE_CORNER: "1000,250",
    }
    # By the upper right corner: wider to the right, taller upwards.
    window._pull_begun(_Press(None, 1000, 250), 1, -1)
    window._pulled(_Press(None, 1100, 200))
    assert (window._size, root.at) == ((1000, 450), (100, 200))

    # Never under the row's width and a few lines: the side that is not
    # pulled stays where it is.
    window._pull_begun(_Press(None, 100, 200), -1, -1)
    window._pulled(_Press(None, 3000, 3000))
    assert (window._size, root.at) == ((380, 180), (720, 470))
    # Let go at its row's width, it follows the row again.
    window._pull_done(None)
    assert window._wide_by_hand is None
    window._pull_begun(_Press(None, 720, 470), -1, -1)
    # No side leaves the screen.
    window._pulled(_Press(None, -5000, -5000))
    assert (window._size, root.at) == ((1100, 650), (0, 0))
    window._pull_begun(_Press(None, 1100, 650), 1, 1)
    window._pulled(_Press(None, 9000, 9000))
    assert (window._size, root.at) == ((1500, 900), (0, 0))
    # A move of the mouse after the edge was let go pulls nothing.
    window._pull_done(None)
    window._pulled(_Press(None, 600, 600))
    assert window._size == (1500, 900)


def test_the_window_grows_to_the_left_so_its_right_corner_stays():
    """The owner, 2026-12-07 23:50: everything at the right, "then not even
    this X at the far right will jump"."""
    desktop = (0, 0, 1920, 1080)

    # The upper right corner stays: the window grows to the left and down.
    assert live_window.opened_at((1500, 300), (800, 500), desktop) == (
        (700, 300),
        (0, 0),
    )
    # No room to the left, or under it: moved right, or up, by so much, and
    # moved back by as much when it is shut.
    assert live_window.opened_at((500, 300), (800, 500), desktop) == (
        (0, 300),
        (-300, 0),
    )
    assert live_window.opened_at((1500, 900), (800, 500), desktop) == (
        (700, 580),
        (0, 320),
    )

    # What is kept from one session to the next is that corner, read as the
    # place of the left one for a row of whatever width it has now.
    assert live_window.from_corner("1500,300", 420) == "1080,300"
    assert live_window.from_corner("1500,300", 500) == "1000,300"
    for nothing in (None, "", "here,there", "300"):
        assert live_window.from_corner(nothing, 420) is None

    # The shut window's corner is told from where it is and how wide; opened
    # and moved to stay on the screen, it is the corner it will go back to.
    window = _bare_window(_Root(700, 580, 420, 46), ())
    assert window._corner() == (1120, 580)
    window._size, window._moved = (800, 500), (0, 320)
    assert window._corner() == (1500, 900)


def test_the_row_keeps_its_right_corner_when_its_width_changes():
    class _Head:
        wide = 420

        def winfo_reqwidth(self):
            return self.wide

    root = _Root(1080, 300, 420, 46)
    window = _bare_window(root, ())
    window._head = _Head()

    window._refit()
    assert root.moves == []
    # With Mark in it, or "Ended · 8:32" for a time, it is wider: to the left.
    window._head.wide = 500
    window._refit()
    assert (root.at, window._row_wide, window._corner()) == (
        (1000, 300),
        500,
        (1500, 300),
    )
    window._head.wide = 420
    window._refit()
    assert root.at == (1080, 300)
    # Open and pulled wide enough, the window stays as it is; too narrow for
    # its row, it grows to the left.
    window._wide_by_hand = 800
    window._size, window._least = (800, 500), (420, 200)
    window._at = (700, 300)
    window._head.wide = 500
    window._refit()
    assert (window._size, window._least, root.moves[-1]) == (
        (800, 500),
        (500, 200),
        (1080, 300),
    )
    window._wide_by_hand = 450
    window._size = (450, 500)
    window._at = (1050, 300)
    window._head.wide = 520
    window._refit()
    assert (window._size, root.at) == ((520, 500), (980, 300))
    # And back to what it was pulled to once the row is narrow again: a row
    # that was wide for a while does not leave the window that wide.
    window._head.wide = 420
    window._refit()
    assert (window._size, root.at) == ((450, 500), (1050, 300))


def test_the_opened_window_not_pulled_follows_its_row_in_and_out():
    """The owner, 2026-12-15: opened while the row still said "Live
    transcript", the window kept that width once the row said only "0:06";
    it is to come up as narrow as it can be pulled."""

    class _Head:
        wide = 520

        def winfo_reqwidth(self):
            return self.wide

    root = _Root(980, 300, 520, 46)
    window = _bare_window(root, ())
    window._head = _Head()
    window._size, window._least = (520, 500), (520, 200)

    # The row gets narrower: so does the window, its right corner staying.
    window._head.wide = 420
    window._refit()
    assert (window._size, window._least, root.at) == (
        (420, 500),
        (420, 200),
        (1080, 300),
    )
    # Once pulled wider with the mouse, it keeps the width it was pulled to.
    window._wide_by_hand = 700
    window._size = (700, 500)
    window._at = (800, 300)
    window._head.wide = 380
    window._refit()
    assert (window._size, window._least) == ((700, 500), (380, 200))


def test_the_signs_are_drawn_in_the_middle_of_their_buttons():
    """The owner, 2026-12-07 23:50, of the pause sign that stood low in its
    button: "can you centre this pause button nicely"."""
    pause, go_on, stop = (
        live_window.face(label)
        for label in (
            live_window.BUTTON_PAUSE,
            live_window.BUTTON_RESUME,
            live_window.BUTTON_STOP,
        )
    )
    for width, height in ((38, 24), (37, 25), (52, 31), (44, 22)):
        for name in (pause, stop):
            cover = live_window.sign(name, width, height)
            assert (len(cover), {len(row) for row in cover}) == (height, {width})
            # As far from the top as from the bottom, from the left as from
            # the right, to the pixel.
            assert cover == cover[::-1] == [row[::-1] for row in cover]
            assert cover[0] == cover[-1] == [0.0] * width
        # Two bars, further apart than one is wide and hardly further than
        # the two are wide together (2026-12-08 01:54: "a little further
        # from each other, a little").
        middle = live_window.sign(pause, width, height)[height // 2]
        runs = "".join("#" if share else "." for share in middle).strip(".")
        bars = [bar for bar in runs.split(".") if bar]
        assert len(bars) == 2 and len(bars[0]) == len(bars[1])
        assert len(bars[0]) < runs.count(".") <= 2 * len(bars[0]) + 1
        # The triangle is the same above and below its middle, and smooth.
        triangle = live_window.sign(go_on, width, height)
        assert triangle == triangle[::-1]
        assert any(0 < share < 1 for row in triangle for share in row)

    # In the picture the sign has its colour, and the button its own around it.
    rows = live_window.rounded(38, 24, 6, "#4c4c50", "#39393c")
    drawn = live_window.signed(rows, pause, "#f5f5f6")
    cover = live_window.sign(pause, 38, 24)
    for y, row in enumerate(drawn):
        for x, shade in enumerate(row):
            assert shade == ("#f5f5f6" if cover[y][x] else rows[y][x])
    mixed = live_window.signed(rows, go_on, "#f5f5f6")
    assert len({shade for row in mixed for shade in row}) > 3


def test_an_arrow_is_drawn_large_alone_and_small_beside_a_word():
    """The owner, 2026-12-28: "only one large arrow that shows whether
    something is folded or spread", in place of "Transcript ∨". Beside a
    word an arrow is the small one of 2026-12-08 01:54 ("place this little
    line by Transcript a little better")."""
    down, up = "∨", "∧"
    assert live_window.face(live_window.BUTTON_OPEN) == down
    assert live_window.face(live_window.BUTTON_SHUT) == up

    def covered(cover):
        return [
            (x, y)
            for y, row in enumerate(cover)
            for x, share in enumerate(row)
            if share
        ]

    for width, height in ((126, 28), (90, 24), (131, 33)):
        both = {}
        for name in (down, up):
            cover = live_window.sign(name, width, height)
            both[name] = points = covered(cover)
            # The same left and right of the button's middle, and smooth.
            assert cover == [row[::-1] for row in cover]
            assert any(0 < share < 1 for row in cover for share in row)
            # Wider than high, and well inside the button.
            across = [x for x, _ in points]
            rows = [y for _, y in points]
            assert max(across) - min(across) > max(rows) - min(rows) > 2
            assert min(rows) > 0 and max(rows) < height - 1
        # One points down and the other up: the same rows, turned over.
        low = max(y for _, y in both[down])
        high = min(y for _, y in both[up])
        tip = [x for x, y in both[down] if y == low]
        ends = [x for x, y in both[down] if y == min(y for _, y in both[down])]
        assert max(tip) - min(tip) < max(ends) - min(ends)
        assert (high, low) == (
            min(y for _, y in both[down]),
            max(y for _, y in both[up]),
        )
        # Beside the word: the word is moved left by a few spaces, and the
        # word with its arrow is in the middle of the button, to a few pixels.
        words, space = 61, 4
        spaces, middle = live_window.beside(width, words, space, height)
        assert spaces >= 1
        placed = covered(live_window.sign(down, width, height, middle))
        left = (width - words - spaces * space) / 2
        right = width - 1 - max(x for x, _ in placed)
        assert abs(left - right) <= space
        # The arrow begins after the word's end, with a gap.
        assert min(x for x, _ in placed) > left + words + 1
        # Alone it is the larger of the two, both ways.
        small = [max(axis) - min(axis) for axis in zip(*placed, strict=True)]
        large = [max(axis) - min(axis) for axis in zip(*both[down], strict=True)]
        assert large[0] > 1.5 * small[0] and large[1] > 1.5 * small[1]

    # In the button it stands in (twice as wide as Pause) the large arrow is
    # in the middle, to the pixel, and leaves room on every side.
    for width, height in ((68, 22), (87, 28), (101, 33)):
        for name in (down, up):
            cover = live_window.sign(name, width, height)
            assert cover == [row[::-1] for row in cover]
            points = covered(cover)
            across = [x for x, _ in points]
            rows = [y for _, y in points]
            assert min(rows) + max(rows) == height - 1
            assert min(across) >= width // 5 and min(rows) >= height // 5


def test_three_dots_open_the_menu_under_themselves():
    """The owner, 2026-12-08 01:54: "three upright dots, as settings, that
    give what a right click anywhere on the row gives"."""
    dots = live_window.face(live_window.BUTTON_MENU)
    assert dots == "⋮"
    for width, height in ((22, 28), (19, 24), (27, 33)):
        cover = live_window.sign(dots, width, height)
        assert cover == cover[::-1] == [row[::-1] for row in cover]
        column = [max(row) for row in cover]
        runs = "".join("#" if share else "." for share in column).strip(".")
        assert len([run for run in runs.split(".") if run]) == 3

    desktop = (0, 0, 1920, 1080)
    # Under the button, left sides in line: the dots are at the row's left
    # end (the owner, 2026-12-28, of where they stood: "somehow between stop
    # and x", where a slip ends the session or takes the window away).
    assert live_window.popup_under((900, 100, 922, 128), (346, 144), desktop, 4) == (
        900,
        132,
    )
    # No room under it: over it. No room to the right: at the screen's side.
    assert live_window.popup_under((900, 1000, 922, 1028), (346, 144), desktop, 4) == (
        900,
        852,
    )
    assert live_window.popup_under((1800, 100, 1822, 128), (346, 144), desktop, 4) == (
        1574,
        132,
    )


def test_the_menu_offers_what_settings_holds_for_the_window():
    """The owner, 2026-12-07 23:50: "some options from the settings directly
    here from the menu", the switch for screenshots first, with the shortcut
    beside hiding."""
    lines = live_window.menu_lines(False, True, "Ctrl+Shift+Space", True)
    assert lines == [
        (live_window.MENU_PRIVATE, "", False),
        (live_window.MENU_MARK, "", True),
        (live_window.MENU_HIDE, "Ctrl+Shift+Space", False),
        (live_window.MENU_RESET, "", False),
    ]
    # Without a shortcut, or once the session is over, nothing would bring a
    # hidden window back: it closes.
    for key, running in (("", True), ("Ctrl+Shift+Space", False)):
        leave = live_window.menu_lines(True, False, key, running)[2]
        assert leave == (live_window.MENU_CLOSE, "", False)

    # Over ✕ the window says that the shortcut shows it again.
    hint = live_window.close_hint("Ctrl+Shift+Space", True)
    assert "Ctrl+Shift+Space or the Live tab shows it again" in hint
    assert "session goes on" in live_window.close_hint("", True)
    assert live_window.close_hint("Ctrl+Shift+Space", False) == "Close"

    # The menu opens under the mouse, the mouse in it; all of it on the screens.
    desktop = (0, 0, 1920, 1080)
    lap = live_window._MENU_LAP
    assert live_window.popup_at((500, 300), (260, 120), desktop) == (
        500 - lap,
        300 - lap,
    )
    x, y = live_window.popup_at((1900, 1060), (260, 120), desktop)
    assert (x, x + 260 <= 1920, y < 1060 <= y + 120) == (1660, True, True)
    assert live_window.popup_at((3, 2), (260, 120), desktop) == (0, 0)


def test_the_scrollbar_has_a_thumb_that_says_where_the_text_stands():
    """The owner, 2026-12-07 23:17, with a picture of the scrollbar in Claude's
    app: "like this, not as you made it"."""
    # A quarter of the text is shown: a thumb a quarter of the bar, at the
    # top, in the middle, at the bottom.
    assert live_window.thumb(0.0, 0.25, 400, 30) == (0, 100)
    assert live_window.thumb(0.375, 0.625, 400, 30) == (150, 100)
    assert live_window.thumb(0.75, 1.0, 400, 30) == (300, 100)
    # All of it shown, or no room: no thumb.
    assert live_window.thumb(0.0, 1.0, 400, 30) is None
    assert live_window.thumb(0.0, 0.5, 20, 30) is None
    # A long text: the thumb is not shorter than its least, and still
    # reaches the bottom at the end.
    assert live_window.thumb(0.99, 1.0, 400, 30) == (370, 30)

    # Dragged, it moves the text to where it stands, and back the same way.
    for first in (0.0, 0.3, 0.75):
        top, length = live_window.thumb(first, first + 0.25, 400, 30)
        assert abs(live_window.scrolled_to(top, length, 400, 0.25) - first) < 0.01
    assert live_window.scrolled_to(-50, 100, 400, 0.25) == 0.0
    assert live_window.scrolled_to(900, 100, 400, 0.25) == 0.75


def test_one_button_opens_and_shuts_the_transcript_with_an_arrow_that_turns():
    """The owner, 2026-12-07: "let it be a simple drop-down button"."""
    # A hollow arrow (the owner, 2026-12-07 23:17: "let it be empty"), down
    # to open and up to shut; what it does is said by the hint over it.
    faces = [
        live_window.face(label)
        for label in (live_window.BUTTON_OPEN, live_window.BUTTON_SHUT)
    ]
    assert faces == ["∨", "∧"]
    assert live_window.BUTTON_OPEN != live_window.BUTTON_SHUT
    # It is the last one named; in the row it stands first of the buttons.
    assert list(live_window.small_buttons(True))[-1] == live_window.BUTTON_OPEN
    assert config.LIVE_WINDOW_TEXT_LINES > config.LIVE_WINDOW_TEXT_LEAST_LINES
    # A little see-through, and never so much that the text is hard to read.
    assert 0.85 <= config.LIVE_WINDOW_OPACITY < 1


def test_the_standing_window_offers_start_while_no_session_runs():
    """The owner, 2026-12-28: "once I start this program, this tool appears at
    once, only it does not start the live transcript, it lets me start it"."""
    shown = live_window.ready()
    assert shown.button == live_window.BUTTON_START
    # In place of a time, and as wide as one: the row is as wide either way.
    assert live_window.brief(shown) == "Ready"
    assert len(live_window.brief(shown)) == live_window._TITLE_CHARACTERS
    # One row: no line under it. The arrow lists the last sessions.
    assert not live_window.shows_line(shown)
    assert shown.controls == (live_window.BUTTON_OPEN,)

    # A start on its way: Start cannot be pressed twice, and the row says so.
    starting = live_window.ready(starting=True)
    assert starting.button == "" and starting.line == "Starting…"
    assert live_window.shows_line(starting)

    # A start that failed says why, and Start can be pressed again.
    failed = live_window.ready(problem="The live transcript needs an OpenAI API key.")
    assert failed.tone == live_window.TONE_FAILED
    assert failed.button == live_window.BUTTON_START
    assert live_window.shows_line(failed) and "API key" in failed.line

    # One of the last sessions is open under the row: its text can be copied.
    assert live_window.BUTTON_COPY in live_window.ready(past=True).controls

    # A session is just over: Start is there at once, and how it ended is said
    # under the row (in red when it failed).
    over = live_window.view(_status(live.STATE_STOPPED), False)
    said = live_window.ended_line(over)
    assert said == "Ended · 12:34 · 12 paragraphs · ≈ $0.11"
    ended = live_window.ready(ended=said)
    assert (ended.button, ended.line) == (live_window.BUTTON_START, said)
    assert ended.tone == live_window.TONE_READY and live_window.shows_line(ended)
    assert live_window.brief(ended) == "Ready"
    failed = live_window.ready(ended="Failed · no sound", failed=True)
    assert failed.tone == live_window.TONE_FAILED


def test_the_last_sessions_are_the_live_rows_of_history_a_line_each():
    import db

    db.init_db()
    rows = (
        ("live 2026-12-27 10-00-00.txt", config.LIVE_MODEL, "Budget  review"),
        ("talk.mp4", "gpt-4o-transcribe", "A recording"),
        ("live 2026-12-28 18-02-00.txt", config.LIVE_MODEL, None),
    )
    for name, model, title in rows:
        db.add_transcription(
            filename=name,
            source_type="audio",
            model=model,
            with_timestamps=True,
            transcript=f"(0:01) Me: the text of {name}",
            duration_minutes=23.4,
            title=title,
        )

    sessions = live.past_sessions(5)
    # Newest first, and only the live ones.
    assert [one["filename"] for one in sessions] == [rows[2][0], rows[0][0]]
    assert [one["title"] for one in sessions] == ["", "Budget  review"]
    assert len(live.past_sessions(1)) == 1
    assert live.past_text(sessions[1]["id"]).endswith(rows[0][0])
    assert live.past_text(10_000) == ""

    # When, for how long, and the title where there is one.
    long = {"created_at": "2026-12-29 04:12:33", "minutes": 23.4, "title": "A  talk"}
    assert live_window.past_line(long) == "29 Dec 04:12 · 23 min · A talk"
    short = {"created_at": "2026-12-08 18:02:00", "minutes": 0.5, "title": ""}
    assert live_window.past_line(short) == "8 Dec 18:02 · 30 s"


def test_the_standing_window_is_the_one_asked_for_while_it_lives(monkeypatch):
    started = []
    monkeypatch.setattr(
        live_window.subprocess,
        "Popen",
        lambda command, **options: started.append(command),
    )

    # None lives: it is started, to stay. The Live tab's button while no
    # session runs asks for the same.
    assert live_window.stand()
    assert started[-1][-1] == "--stay"
    assert live_window.show(None)
    assert [command[-1] for command in started] == ["--stay", "--stay"]

    # It lives: it is asked back, and no window of a session's own is opened
    # beside it, neither by the session nor from the tab.
    held = live.hold_window(None)
    assert held is not None and live.hold_window(None) is None
    assert live_window.stand() and live_window.show(None)
    assert live_window.show(4242) and live_window.start()
    assert len(started) == 2
    assert not live.window_asked(4242)
    assert live.window_asked(None) and not live.window_asked(None)

    # A session's own window that was there before it leaves at its next look.
    world = {"running": True, "status": _status()}
    monkeypatch.setattr(live, "is_running", lambda: world["running"])
    monkeypatch.setattr(live, "read_status", lambda: world["status"])
    monkeypatch.setattr(live, "pause_asked", lambda: False)
    own = object.__new__(live_window._Window)
    own._session = 4242
    assert own._look() is True

    # A second one that is started all the same leaves and asks the first.
    built = []
    monkeypatch.setattr(live_window, "_Window", lambda *given: built.append(given))
    assert live_window.main(["--stay"]) == 0
    assert built == [] and live.window_asked(None)
    held.close()
    assert not live.window_is_up(None)


def test_the_window_comes_up_with_the_app_unless_settings_says_no(monkeypatch):
    import db

    stood = []
    monkeypatch.setattr(live_window, "stand", lambda: stood.append(True) or True)
    monkeypatch.setattr(live_window, "_WINDOWS", True)
    db.init_db()

    assert live.chosen_settings().window_stay
    assert live_window.with_the_app() and stood == [True]

    db.set_preference(live.PREFERENCE_WINDOW_STAY, live.WINDOW_OFF)
    assert not live.chosen_settings().window_stay
    assert not live_window.with_the_app() and stood == [True]

    # Where a session's sound cannot be captured there is nothing to start.
    db.set_preference(live.PREFERENCE_WINDOW_STAY, live.WINDOW_ON)
    monkeypatch.setattr(live_window, "_WINDOWS", False)
    assert not live_window.with_the_app() and stood == [True]


def test_start_in_the_window_starts_what_the_live_tab_would(monkeypatch):
    import db

    db.init_db()
    db.set_preference(live.PREFERENCE_LANGUAGES, "sr, en")
    db.set_preference(live.PREFERENCE_QUIET_STOP, "7")
    asked = []
    monkeypatch.setattr(live, "start_process", lambda *given: asked.append(given))
    chosen = live.chosen_settings()

    assert live_window.start_session() is None

    # No key of its own (the settings'), the microphone listened to, and no
    # window asked for: the one that stands shows the session.
    assert asked == [
        (
            None,
            ("sr", "en"),
            chosen.keywords,
            True,
            chosen.delay,
            chosen.who,
            7.0,
            False,
            chosen.paragraph_pause,
        )
    ]


def _standing_window(kept_open: bool = False):
    """A standing window without a screen: what it would draw, open and shut."""
    import queue

    window = object.__new__(live_window._Window)
    window._stays = window._idle = True
    window._session = None
    window._alive = object()
    window._hidden = False
    window._known = False
    window._over_since = None
    window._asked = False
    window._starting = None
    window._start_said = queue.Queue()
    window._problem = ""
    window._past = None
    window._past_text = ""
    window._past_shown = None
    window._open = False
    window._button = "button"
    window._live = {"button": True}
    drawn, opened = [], []

    def draw(shown):
        window._shown = shown
        drawn.append(shown)

    def set_open(open_, keep=True):
        window._open = open_
        opened.append((open_, keep))

    window._draw = draw
    window._set_open = set_open
    window._follow_settings = lambda: None
    window._fill = lambda status, anew=False: None
    window._fill_past = lambda anew=False: None
    window._stay_on_screen = lambda: (0, 0)
    window._under_mouse = lambda: False
    window._stored = lambda: (
        {live_window.PREFERENCE_OPEN: live.WINDOW_ON} if kept_open else {}
    )
    return window, drawn, opened


def test_the_standing_window_shows_a_session_and_offers_start_at_its_end(monkeypatch):
    """The owner, 2026-12-29: it "stands as one row with a button for the
    start"; after Stop "it takes long before a new session can be started";
    and "when the transcript is open and I stop the session, it folds by
    itself: if it is open, let it always be open"."""
    world = {"running": False, "status": _status(live.STATE_STOPPED, pid=111)}
    clock = [100.0]
    monkeypatch.setattr(live, "is_running", lambda: world["running"])
    monkeypatch.setattr(live, "read_status", lambda: world["status"])
    monkeypatch.setattr(live, "pause_asked", lambda: False)
    monkeypatch.setattr(live, "read_text", lambda path: "(0:01) Me: the text\n")
    monkeypatch.setattr(live_window.time, "monotonic", lambda: clock[0])
    window, drawn, opened = _standing_window()
    window._open = True
    refilled = []
    window._refill = lambda: refilled.append(window._past and window._past["id"])

    # Yesterday's status is still in the folder and nothing runs: Start.
    assert window._look() is False
    assert drawn[-1] == live_window.ready()

    # A session comes up, whoever started it: it is shown, with Stop. The
    # window was open and stays so: the transcript takes the list's place.
    world.update(running=True, status=_status(pid=222))
    assert window._look() is False
    assert drawn[-1].button == live_window.BUTTON_STOP
    assert (window._session, window._idle) == (222, False)
    assert refilled == [None] and opened == []

    # Stopped: Start is there at once, and how it ended is said under the row.
    # Nothing shuts: the transcript of that session stays, to read and copy.
    stopped = _status(live.STATE_STOPPED, pid=222)
    world.update(running=False, status=stopped)
    assert window._look() is False
    said = live_window.ended_line(live_window.view(stopped, False))
    assert window._idle
    assert drawn[-1] == live_window.ready(past=True, ended=said)
    assert drawn[-1].button == live_window.BUTTON_START
    assert live_window.BUTTON_COPY in drawn[-1].controls
    assert window._past["id"] == stopped["transcript"]
    assert window._past_text == "(0:01) Me: the text"
    assert refilled == [None, stopped["transcript"]] and opened == []

    # The words stay for a few seconds, longer while the mouse is on the
    # window; then the row alone says "Ready". The transcript is still there.
    window._under_mouse = lambda: True
    clock[0] += config.LIVE_WINDOW_END_SECONDS
    window._look()
    assert drawn[-1].line == said
    window._under_mouse = lambda: False
    clock[0] += config.LIVE_WINDOW_END_SECONDS
    window._look()
    assert drawn[-1] == live_window.ready(past=True)
    assert window._open and opened == []

    # Shut, it stays shut through the next session and its end.
    window._open = False
    window._past = None
    world.update(running=True, status=_status(pid=333))
    window._look()
    assert window._session == 333 and drawn[-1].button == live_window.BUTTON_STOP
    ended = _status(live.STATE_STOPPED, pid=333, message="No speech for 10 minutes.")
    world.update(running=False, status=ended)
    window._look()
    assert window._idle and window._past is None and opened == []

    # It ended by itself, which is news: the words stay, however long, until
    # Start is pressed (or the window is hidden).
    clock[0] += 3600
    window._look()
    assert "No speech for 10 minutes." in drawn[-1].line
    assert drawn[-1].button == live_window.BUTTON_START

    class _Thread:
        def __init__(self, target, daemon):
            pass

        def start(self):
            pass

    monkeypatch.setattr(live_window.threading, "Thread", _Thread)
    window._pressed()
    assert drawn[-1] == live_window.ready(starting=True)


def test_the_window_looks_sooner_while_something_is_waited_for():
    """The owner, 2026-12-29: "why does it take so long to start a session"."""
    window, _, _ = _standing_window()
    window._shown = live_window.ready()
    assert window._look_after() == config.LIVE_WINDOW_REFRESH_MS
    # A start on its way, a session that connects, the last words after Stop.
    window._starting = 12.0
    assert window._look_after() == config.LIVE_WINDOW_QUICK_REFRESH_MS
    window._starting = None
    window._shown = live_window.view(_status(live.STATE_STARTING), True)
    assert window._look_after() == config.LIVE_WINDOW_QUICK_REFRESH_MS
    window._shown = live_window.view(_status(), True)
    assert window._look_after() == config.LIVE_WINDOW_REFRESH_MS
    window._asked = True
    assert window._look_after() == config.LIVE_WINDOW_QUICK_REFRESH_MS
    assert config.LIVE_WINDOW_QUICK_REFRESH_MS < config.LIVE_WINDOW_REFRESH_MS


def test_start_in_the_standing_window_says_why_nothing_started(monkeypatch):
    world = {"running": False, "status": None, "problem": "No sound device."}
    monkeypatch.setattr(live, "is_running", lambda: world["running"])
    monkeypatch.setattr(live, "read_status", lambda: world["status"])
    monkeypatch.setattr(live, "pause_asked", lambda: False)
    monkeypatch.setattr(live_window, "start_session", lambda: world["problem"])
    threads = []

    class _Thread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            threads.append(self.target)

    monkeypatch.setattr(live_window.threading, "Thread", _Thread)
    window, drawn, _ = _standing_window()

    # A press on Start: on its way, and a second press starts nothing more.
    window._pressed()
    window._pressed()
    assert len(threads) == 1
    assert drawn[-1] == live_window.ready(starting=True)

    # The start answers that nothing started: the row says why, with Start.
    threads.pop()()
    window._look()
    assert drawn[-1] == live_window.ready(problem="No sound device.")

    # The next press takes the words away; this time the session comes up.
    world["problem"] = None
    window._pressed()
    assert drawn[-1] == live_window.ready(starting=True)
    world.update(running=True, status=_status(pid=555))
    threads.pop()()
    window._look()
    assert window._session == 555 and drawn[-1].button == live_window.BUTTON_STOP


def test_the_standing_window_is_hidden_or_closed_whether_a_session_runs_or_not():
    # Its menu offers both: hidden it comes back with the shortcut, closed
    # with the Live tab's button or the next start of the app.
    lines = live_window.menu_lines(True, False, "Ctrl+Shift+Space", False, stays=True)
    assert lines[2:] == [
        (live_window.MENU_HIDE, "Ctrl+Shift+Space", False),
        (live_window.MENU_CLOSE, "", False),
        (live_window.MENU_RESET, "", False),
    ]
    bare = live_window.menu_lines(True, False, "", True, stays=True)
    assert [line[0] for line in bare[2:]] == [
        live_window.MENU_CLOSE,
        live_window.MENU_RESET,
    ]

    hint = live_window.close_hint("Ctrl+Shift+Space", False, stays=True)
    assert hint.startswith("Hide") and "Ctrl+Shift+Space" in hint
    assert "Live tab opens it again" in live_window.close_hint("", False, stays=True)

    # ✕ hides it while the shortcut can show it again, also with no session.
    done = []
    window, _, _ = _standing_window()
    window._hide = lambda: done.append("hidden")
    window._hides = lambda: True
    window._closed()
    assert done == ["hidden"]
