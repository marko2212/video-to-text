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
    # After the end only the text is left to take.
    assert over.controls == failed.controls == (live_window.BUTTON_COPY,)
    assert nothing_said.controls == ()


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
        controls=(live_window.BUTTON_COPY,),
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
