"""The small window of a live transcript: what it shows, and how it is started.

The window itself needs a screen; these look at what it would show for a
session's status, where it would stand, and the process it is started as.
"""

import os
import sys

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
    # The button has room for what it says while the text is open, and Copy
    # all for what it says while a part is selected.
    widths = live_window.small_buttons(False)
    assert widths[live_window.BUTTON_OPEN] >= len(live_window.BUTTON_SHUT)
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
        x, y = place.lstrip("+").split("+")
        self.at = (int(x), int(y))
        self.moves.append(self.at)


class _Press:
    def __init__(self, widget, x, y):
        self.widget, self.x_root, self.y_root = widget, x, y


def _bare_window(root, grips):
    window = object.__new__(live_window._Window)
    window._root = root
    window._grips = grips
    window._held = False
    window._grip = (0, 0)
    window._moved = (0, 0)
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

    # By its title it moves as before, and the place is kept.
    window._gripped(_Press(title, 150, 260))
    window._dragged(_Press(title, 190, 300))
    window._dropped(_Press(title, 190, 300))
    assert root.moves == [(140, 240)]
    assert kept == ["140,240"]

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


def test_one_button_opens_and_shuts_the_transcript_with_an_arrow_that_turns():
    """The owner, 2026-12-07: "let it be a simple drop-down button"."""
    name, arrow = live_window.BUTTON_OPEN.split()
    assert live_window.BUTTON_SHUT.split()[0] == name
    assert (arrow, live_window.BUTTON_SHUT.split()[1]) == ("▼", "▲")
    # It is the last one, and stands apart from the others.
    assert list(live_window.small_buttons(True))[-1] == live_window.BUTTON_OPEN
    assert config.LIVE_WINDOW_TEXT_CHARACTERS > live_window._LINE_CHARACTERS
