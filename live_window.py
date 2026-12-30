"""The small window that says a live transcript is running, with its Stop button.

A meeting's transcript runs in a process nobody sees (:mod:`live`): started
from the page it outlives the browser tab, started by an agent it has no page
at all. This window is the sign that this computer is listening. Since
2026-12-29 it also comes up with the app and stands there while no session
runs, as one row with Start in Stop's place (the owner, 2026-12-28: "once I
start this program, this tool appears at once, only it does not start the
live transcript, it lets me start it"); it shows every session that runs,
however it was started, goes back to that row once the session is over, and
its arrow then lists the last sessions History keeps. What is
always there is one short row (the owner, 2026-12-07: "the main menu very
short"): three dots for the menu, a dot, for how long, how loud each side
is, a mark for this moment (when Settings gives it one), "Copy all", an
arrow, Pause and Resume, Stop and ✕, all at the right; a line under it only
when something is the matter. The arrow drops the whole transcript down
under the row, in a window as wide as the row, so that nothing in the row
moves (the owner, 2026-12-07 23:50): who said what and when, to read back,
select and copy without going to the browser. Opened, the window is pulled
wider, narrower, taller or lower with the mouse, by any of its sides and
corners as any window is; wider, it grows to the left and stays so for that
session, and the next time it comes up as wide as its row again, as high as
it was left. The three dots, or a click with the right button on the row,
open a small menu with what Settings holds for the window (out of
screenshots or not, the Mark button), hiding it, and its size and place.
It is grey, a little see-through, with rounded corners and rounded buttons.
It stays on top of the other windows, is left out of screenshots and screen
sharing where Windows can do that (unless Settings says otherwise), can be
dragged to wherever it is not in the way (it comes back there the next
time), and is hidden and shown again with a shortcut that works from any
program (:mod:`hotkey`).

It is a process of its own, started by the page as the app starts (the
one that stands) or by the session's process (``cli.py live``, where none
stands), and tied to a session only through the session's state folder: it reads the
status (:func:`live.read_status`) and asks for a stop, a pause or a mark the
way any other process does (:func:`live.request_stop`). So a fault in a window
cannot end a meeting's transcript. What it shows is decided by :func:`view`,
which knows nothing of windows and is what the tests look at.
"""

import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import db
import hotkey
import live
import usage
from config import (
    BASE_DIR,
    LIVE_QUIET_WARNING_MINUTES,
    LIVE_WHO_BOTH,
    LIVE_WHO_LABELS,
    LIVE_WHO_ME,
    LIVE_WHO_THEM,
    LIVE_WINDOW_DONE_SECONDS,
    LIVE_WINDOW_END_SECONDS,
    LIVE_WINDOW_HINT_MS,
    LIVE_WINDOW_INPUT_POLL_MS,
    LIVE_WINDOW_MARGIN,
    LIVE_WINDOW_MENU_AWAY_SECONDS,
    LIVE_WINDOW_OPACITY,
    LIVE_WINDOW_PAST_SESSIONS,
    LIVE_WINDOW_QUICK_REFRESH_MS,
    LIVE_WINDOW_REFRESH_MS,
    LIVE_WINDOW_START_SECONDS,
    LIVE_WINDOW_TEXT_LEAST_LINES,
    LIVE_WINDOW_TEXT_LINES,
    LIVE_WINDOW_WORDS,
)
from logger import enable_file_log, get_logger

logger = get_logger(__name__)

# What the session is doing, as the window colours it.
TONE_WAITING = "waiting"
TONE_LISTENING = "listening"
TONE_WARNING = "warning"
TONE_PAUSED = "paused"
TONE_ENDED = "ended"
TONE_FAILED = "failed"
# No session runs: the window that stands with the app offers to start one.
TONE_READY = "ready"

BUTTON_STOP = "Stop"
BUTTON_CLOSE = "Close"
# What stands in Stop's place while no session runs, in the window that
# stands with the app; and what that window's row then says in place of a
# time (as many letters as "12:34" has, so the row is as wide either way).
BUTTON_START = "Start"
TITLE_READY = "Ready"
# What the row says in the time's place while a session connects: a time too,
# so the row is as wide as it will be (it said "Live transcript" until
# 2026-12-29, and the window was wider for those seconds; the owner: "only for
# a moment it shows Live transcript and the panel is somehow wider, then it
# goes back to the usual narrower one. I do not know what for").
TITLE_CONNECTING = "0:00"
# What the hints say of Start and of the arrow while no session runs, and
# what the part under the row then shows: the last sessions History keeps,
# and above one of them the way back to the list.
HINT_START = "Start a live transcript · as the Live tab's Settings say"
HINT_PAST = "Show the last sessions"
HINT_PAST_SHUT = "Shut the last sessions"
PAST_HEAD = "Last sessions"
PAST_NONE = "No live session is in History yet."
PAST_BACK = "‹ Last sessions"
# The small buttons of the row. Pause and Resume share a place.
BUTTON_PAUSE = "Pause"
BUTTON_RESUME = "Resume"
BUTTON_MARK = "Mark"
BUTTON_COPY = "Copy all"
# What Copy all says while some of the opened transcript is selected: it
# copies that part.
BUTTON_COPY_PART = "Copy part"
# The button that opens the whole transcript under the window's row, and what
# it is called while that is open (the hint over it says so). On it stands
# one large arrow and no word: down while the transcript is shut, up while it
# is open (the owner, 2026-12-28: the button with the word "is somehow too
# large, it takes room; I would put only one large arrow that shows whether
# something is folded or spread"). Until then it said "Transcript ∨", a small
# hollow arrow after the word (2026-12-07: "Show all" and "Show less" did not
# look like the same button; ▼ and ▲ before 23:17).
BUTTON_OPEN = "Open the transcript"
BUTTON_SHUT = "Shut the transcript"
# What the buttons of the short row show in place of their names: signs, as
# on any player, so that the row stays short.
# The three dots open the window's menu, as a click with the right button on
# the row does (the owner, 2026-12-08 01:54: "three upright dots, as
# settings").
BUTTON_MENU = "Settings"
_FACES = {
    BUTTON_PAUSE: "⏸",
    BUTTON_RESUME: "▶",
    BUTTON_STOP: "■",
    BUTTON_MENU: "⋮",
    BUTTON_OPEN: "∨",
    BUTTON_SHUT: "∧",
}
# What a button too narrow for what it has to say shows instead ("Not done"
# on the pause sign).
_FACE_FAILED = "!"
# The arrows, and which way each points: down, up. One stands alone in its
# button (the one that opens the transcript); a button's words can end with
# one too ("More ∨"), which is then drawn small beside them.
_ARROWS = {"∨": 1, "∧": -1}
# The signs are drawn into the buttons' pictures, not written: a letter's
# place in its line is the font's business, and the pause sign written as a
# letter stood low in its button (the owner, 2026-12-07 23:50: "can you
# centre this pause button nicely"; before that ❚❚ had its two bars too far
# apart). So did the arrow after "Transcript", small and down at the foot of
# the letters (2026-12-08 01:54: "place this little line better"). A sign is
# this share of the button's height.
_DRAWN = frozenset(_FACES.values()) | frozenset(_ARROWS)
_SIGN_SHARE = 0.42
# Of a sign's height: how wide each bar of the pause sign is and how far
# apart the two are (wider apart since 2026-12-08 01:54: "a little further
# from each other, a little"; 0.34 before); how wide the triangle is, and
# how far right of the middle it stands.
_PAUSE_BAR = 0.26
_PAUSE_GAP = 0.5
_GO_ON_WIDE = 0.9
_GO_ON_RIGHT = 0.08
# Of a sign's height: how wide an arrow beside words is, how high, how thick
# its line, how far it stands from the words it follows, and how far under
# the button's middle (where the middle of the letters is).
_ARROW_WIDE = 0.62
_ARROW_HIGH = 0.31
_ARROW_LINE = 0.11
_ARROW_GAP = 0.45
_ARROW_LOW = 0.1
# The same for an arrow that stands alone in its button: a large one, in the
# button's middle (the owner, 2026-12-28: "one large arrow"; larger still
# with its button on 2026-12-29: 1.4, 0.66 and 0.18 before).
_ARROW_ALONE_WIDE = 1.7
_ARROW_ALONE_HIGH = 0.8
_ARROW_ALONE_LINE = 0.2
# Of a sign's height: the radius of each of the three dots, and how far the
# outer two are from the middle one. And how wide their button is, of its
# height.
_DOT_RADIUS = 0.125
_DOT_APART = 0.42
_DOTS_WIDE = 0.8
# By how many pixels the menu laps over the mouse that opened it.
_MENU_LAP = 8
# The window's menu (a click with the right button on the row): what each of
# its lines says. The first two are switches that Settings holds too.
MENU_PRIVATE = "Keep out of screenshots and screen sharing"
MENU_MARK = "Mark button"
MENU_HIDE = "Hide the window"
MENU_CLOSE = "Close the window"
MENU_RESET = "Reset size and place"
_MENU_ON = "✓"
# How many characters the row's title is wide at least: a time under an
# hour, so the buttons after it stand still until then.
_TITLE_CHARACTERS = 5
# The pointer over each strip of the window's edge, by the sides it pulls
# (left or right, up or down).
_EDGE_CURSORS = {
    (-1, -1): "size_nw_se",
    (1, 1): "size_nw_se",
    (1, -1): "size_ne_sw",
    (-1, 1): "size_ne_sw",
    (-1, 0): "sb_h_double_arrow",
    (1, 0): "sb_h_double_arrow",
    (0, -1): "sb_v_double_arrow",
    (0, 1): "sb_v_double_arrow",
}
# What every title of a session that is over begins with; the short row
# leaves it out.
_TITLE_LEAD = "Live transcript "

# Where the window was dragged to, kept with the other choices in the history
# database: "x,y" of its upper right corner, the one that stays where it is
# when the window grows (`PREFERENCE_AT`, "x,y" of its upper left corner, is
# what was kept until 2026-12-07 and is read where no corner is kept yet).
# Whether the whole transcript was open in it when it was last used, and how
# large it was pulled with the mouse while open: "width,height" in pixels.
# Only the height is taken back at the next opening (`sized`): the window
# always comes up as wide as its row (the owner, 2026-12-28).
PREFERENCE_CORNER = "live_window_corner"
PREFERENCE_AT = "live_window_at"
PREFERENCE_OPEN = "live_window_open"
PREFERENCE_SIZE = "live_window_size"

# Neutral greys, lighter above and darker where the transcript is (the owner,
# 2026-12-07, of another program's window: "this contrast of colours suits
# me").
_BACKGROUND = "#39393c"
_TITLE = "#f5f5f6"
_FAINT = "#a5a5ab"
# The thin line Windows draws around the window: on a dark background it
# would drown without one (the owner, 2026-12-07).
_FRAME = "#6a6a70"
# The opened transcript: its background, a selection in it, and the colour of
# each side's label (the keys of :data:`config.LIVE_WHO_LABELS`).
_TEXT_BACKGROUND = "#29292b"
_TEXT_COLOUR = "#ececee"
_SELECTION = "#2f5d9a"
_WHO_COLOURS = {
    LIVE_WHO_ME: "#7ee787",
    LIVE_WHO_THEM: "#79c0ff",
    LIVE_WHO_BOTH: "#d2a8ff",
}
# How the opened transcript's stretches are called: a paragraph's time, and
# the words of a turn that is not final yet.
STYLE_TIME = "time"
STYLE_TAIL = "tail"
# A line of the opened part that is clicked: one of the last sessions, the
# way back to their list.
STYLE_LINK = "link"
_PAST_TAG = "past-{}"
_PAST_BACK_TAG = "past-back"
# The dot, and the second line, by tone. A listening dot is red, as on any
# recorder, and changes shade with every look at the status: a window that
# has stopped looking shows it by standing still.
_DOT = {
    TONE_WAITING: ("#8b949e", "#8b949e"),
    TONE_LISTENING: ("#ff4d4f", "#a8282b"),
    TONE_WARNING: ("#f5a524", "#f5a524"),
    # Paused: the dot stands still, in the colour of a warning. Nothing is
    # being heard, and that must not look like listening.
    TONE_PAUSED: ("#f5a524", "#f5a524"),
    TONE_ENDED: ("#8b949e", "#8b949e"),
    TONE_FAILED: ("#ff4d4f", "#ff4d4f"),
    TONE_READY: ("#8b949e", "#8b949e"),
}
_LINE = {
    TONE_WAITING: "#c9c9ce",
    TONE_LISTENING: "#c9c9ce",
    TONE_WARNING: "#f5c56b",
    TONE_PAUSED: "#f5c56b",
    TONE_ENDED: "#c9c9ce",
    TONE_FAILED: "#ff9b9b",
    TONE_READY: "#c9c9ce",
}
# Stop, and Close after the end: the button, the button under the mouse, its
# sign or word. A soft red (the owner, 2026-12-07 23:17: "a little gentler,
# pastel"; it was #d1373a).
_STOP_COLOURS = ("#d9797b", "#e38f91", "#ffffff")
# Start: a soft green, as soft as Stop's red.
_START_COLOURS = ("#5f9f78", "#72b28b", "#ffffff")
_CLOSE_COLOURS = ("#4c4c50", "#5b5b60", "#f5f5f6")
# The small buttons: their background, their text, and the text of one that
# cannot be pressed just now; then the line around each and its background
# under the mouse. Lighter than the window and with a line of their own: in
# one shade of grey nobody saw where a button ends (the owner, 2026-12-07).
_SMALL_COLOURS = ("#4c4c50", "#f5f5f6", "#8f8f95")
_SMALL_BORDER = "#66666c"
_SMALL_HOVER = "#5b5b60"
# The thumb of the opened transcript's scrollbar, and under the mouse.
_SCROLL = "#66666c"
_SCROLL_HOVER = "#8a8a90"
# The bars that show how loud each side is: what each is called (as the
# transcript names the sides), the colour of each side's speech (the colour
# its name has in the opened transcript, so the two thin bars of the short
# row need no words), and the colours of an empty bar and of sound too quiet
# to count as speech.
_LEVEL_LABELS = {
    live.SIDE_SPEAKERS: "Them",
    live.SIDE_MICROPHONE: "Me",
    live.SIDE_RECORDING: "Sound",
}
_LEVEL_SHADES = {
    "Them": _WHO_COLOURS[LIVE_WHO_THEM],
    "Me": _WHO_COLOURS[LIVE_WHO_ME],
    "Sound": _WHO_COLOURS[LIVE_WHO_BOTH],
}
_LEVEL_COLOURS = ("#4c4c50", "#8f8f95")
# How round a button's corners are: this share of its height (about what
# the buttons of Claude's own app have; the owner, 2026-12-07: "not as round
# as that one, as in Claude Code"), smoothed over this many points a pixel.
_ROUND_SHARE = 0.28
_ROUND_SAMPLES = 4
# Windows 11: the attributes that round a window's corners and colour the
# thin line around it, and the value for "round".
_DWMWA_WINDOW_CORNER_PREFERENCE = 33
_DWMWA_BORDER_COLOR = 34
_DWMWCP_ROUND = 2
# Windows: the root window of a chain, the value that leaves a window out of
# screen captures (Windows 10 2004 and later), and where the screen's usable
# part and the whole desktop of several monitors are asked for.
_GA_ROOT = 2
_WDA_NONE = 0x00
_WDA_EXCLUDEFROMCAPTURE = 0x11
# A shortcut that works from any program: the message Windows sends for it,
# the one that ends the thread waiting for it, "do not repeat while the keys
# are held", and the number this window gives its one shortcut.
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_MOD_NOREPEAT = 0x4000
_HOTKEY_ID = 1
_SHORTCUT_START_SECONDS = 2.0
# The mouse wheel: its message, where a window keeps the procedure that takes
# its messages, how much one notch of the wheel is, and how many lines of the
# opened transcript a notch turns.
_WM_MOUSEWHEEL = 0x020A
_GWLP_WNDPROC = -4
_WHEEL_NOTCH = 120
_WHEEL_LINES = 3
# A window's extended style, and the one that says "do not make me the active
# window when I am clicked".
_GWL_EXSTYLE = -20
_WS_EX_NOACTIVATE = 0x08000000
_SPI_GETWORKAREA = 48
_SM_VIRTUAL_SCREEN = (76, 77, 78, 79)
# The clipboard: text as UTF-16, in memory Windows can move, and how often and
# how far apart the clipboard is asked for while another program holds it.
_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_CLIPBOARD_TRIES = 10
_CLIPBOARD_RETRY_SECONDS = 0.02
# Whether this is Windows: a session's sound capture is Windows' own, so the
# window with Start comes up with the app only there.
_WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class View:
    """What the window shows at one moment.

    Attributes:
        tone: One of the ``TONE_`` values: how the dot and the second line
            are coloured.
        title: The first line: what the session is doing, and for how long.
        line: The second line: the newest words, or what is the matter.
        button: The button's label: Stop while a session runs, Close after;
            empty while a stop that was asked for is on its way.
        over: The session has ended.
        news: It ended in a way nobody asked for (by itself, or it failed),
            so the window stays until it is closed.
        controls: The small buttons that can be pressed now, by their labels
            (``BUTTON_PAUSE`` or ``BUTTON_RESUME``, ``BUTTON_MARK``,
            ``BUTTON_COPY``, ``BUTTON_OPEN``). The others are drawn but
            cannot be pressed.
        levels: How loud each side is, while the session listens: for each
            a label (as the transcript names the sides), how much of its bar
            is filled (0 to 1), and whether that counts as speech.
    """

    tone: str
    title: str
    line: str
    button: str = BUTTON_STOP
    over: bool = False
    news: bool = False
    controls: tuple[str, ...] = ()
    levels: tuple[tuple[str, float, bool], ...] = ()


def _span(seconds: float) -> str:
    """Say a length of time roughly: ``45 s`` under a minute, else ``8 min``."""
    return f"{int(seconds // 60)} min" if seconds >= 60 else f"{int(seconds)} s"


def _newest(status: dict[str, Any]) -> str:
    """Return the end of what was said last: the words not final yet, else the text."""
    tail = " ".join(str(status.get("tail") or "").split())
    said = tail or " ".join(str(status.get("last") or "").split())
    if len(said) > LIVE_WINDOW_WORDS:
        said = "…" + said[-LIVE_WINDOW_WORDS:].lstrip()
    return said


def _levels(status: dict[str, Any]) -> tuple[tuple[str, float, bool], ...]:
    """Return a status's levels as the bars the window draws (see ``View.levels``)."""
    levels = status.get("levels") or {}
    return tuple(
        (label, live.level_share(levels[side]), live.level_loud(levels[side]))
        for side, label in _LEVEL_LABELS.items()
        if side in levels
    )


def view(status: dict[str, Any] | None, running: bool) -> View:
    """Decide what the window shows for a session's status.

    Args:
        status: What the session last said about itself (see
            :func:`live.read_status`).
        running: Whether a session holds the lock right now.

    Returns:
        The two lines, their tone and the button.
    """
    status = status or {}
    state = status.get("state")
    clock = live.format_clock(status.get("seconds") or 0)
    # The whole text can be copied, and opened, for as long as there is a
    # file of it.
    copy = (BUTTON_COPY, BUTTON_OPEN) if status.get("transcript") else ()
    if running:
        if state != live.STATE_RUNNING:
            return View(TONE_WAITING, "Live transcript", "Connecting to OpenAI…")
        limit = (status.get("quiet_stop_minutes") or 0) * 60
        quiet = status.get("quiet_seconds") or 0
        # A limit shorter than twice the warning warns from its half on.
        ending = limit and quiet >= max(
            limit - LIVE_QUIET_WARNING_MINUTES * 60, limit / 2
        )
        left = _span(max(0, limit - quiet))
        if status.get("paused"):
            return View(
                TONE_PAUSED,
                f"Paused · {clock}",
                f"Nothing is heard. Stops by itself in {left}."
                if ending
                else "Nothing is heard until Resume.",
                controls=(BUTTON_RESUME, BUTTON_MARK, *copy),
            )
        title = f"Listening · {clock}"
        controls = (BUTTON_PAUSE, BUTTON_MARK, *copy)
        levels = _levels(status)
        if status.get("connected") is False:
            return View(
                TONE_WARNING,
                title,
                "The connection is away: nothing is transcribed until it is back.",
                controls=controls,
                levels=levels,
            )
        if ending:
            return View(
                TONE_WARNING,
                title,
                f"No speech for {_span(quiet)}: stops by itself in {left}.",
                controls=controls,
                levels=levels,
            )
        said = _newest(status) or "Nothing has been said yet."
        return View(TONE_LISTENING, title, said, controls=controls, levels=levels)
    message = str(status.get("message") or "")
    if state == live.STATE_FAILED:
        return View(
            TONE_FAILED,
            "Live transcript failed",
            message or "It stopped on an error.",
            BUTTON_CLOSE,
            over=True,
            news=True,
            controls=copy,
        )
    if state in (live.STATE_STOPPED, live.STATE_DONE):
        paragraphs = status.get("paragraphs") or 0
        cost = usage.format_usd(status.get("cost_usd") or 0, estimated=True)
        summary = "Nothing was said."
        if paragraphs:
            summary = f"{paragraphs} paragraphs · {cost}"
        return View(
            TONE_ENDED,
            f"Live transcript ended · {clock}",
            f"{message} {summary}" if message else summary,
            BUTTON_CLOSE,
            over=True,
            news=bool(message),
            controls=copy,
        )
    # Its status still says "running" and nothing runs: nobody let it finish.
    return View(
        TONE_FAILED,
        "Live transcript ended",
        "It ended without saying how: its process was closed. The text up to "
        "there is in its file.",
        BUTTON_CLOSE,
        over=True,
        news=True,
        controls=copy,
    )


def ready(
    starting: bool = False,
    problem: str = "",
    past: bool = False,
    ended: str = "",
    failed: bool = False,
) -> View:
    """Decide what the window that stands with the app shows while no session runs.

    Args:
        starting: Start was pressed and the session is not up yet.
        problem: Why the last press on Start started nothing; empty when it
            did, or was not pressed.
        past: One of the last sessions is open under the row.
        ended: How the session that was just over ended (`ended_line`), for
            as long as that is to be said; else empty.
        failed: That session failed.

    Returns:
        The row with Start in Stop's place, and a line under it only while a
        start is on its way or has failed, or to say how the last session
        ended. Start can be pressed as soon as a session is over (the owner,
        2026-12-29: after Stop "it takes long before a new session can be
        started"; it came back after eight seconds before). The arrow can
        always be pressed (it lists the last sessions), "Copy all" while one
        of them is open.
    """
    controls = (BUTTON_OPEN, BUTTON_COPY) if past else (BUTTON_OPEN,)
    if starting:
        return View(TONE_READY, TITLE_READY, "Starting…", "", controls=controls)
    if problem:
        return View(TONE_FAILED, TITLE_READY, problem, BUTTON_START, controls=controls)
    tone = TONE_FAILED if ended and failed else TONE_READY
    return View(tone, TITLE_READY, ended, BUTTON_START, controls=controls)


def ended_line(shown: View) -> str:
    """Say in one line how a session ended, for the row with Start.

    Args:
        shown: What :func:`view` gives for the session that is over.

    Returns:
        ``Ended · 8:32 · 12 paragraphs · ≈ $0.11``: what the row and the line
        under it say in a window that stays on the session's end.
    """
    return f"{brief(shown)} · {shown.line}"


def ended_session(status: dict[str, Any]) -> dict[str, Any]:
    """Describe the session that was just over the way a past one is described.

    For the transcript that stays open under the row when its session ends
    (History may not have its row yet).

    Args:
        status: What the session last said about itself.

    Returns:
        As one of :func:`live.past_sessions`, with the session's transcript
        file in place of a History row.
    """
    return {
        "id": str(status.get("transcript") or ""),
        "title": "",
        "created_at": str(status.get("started_at") or ""),
        "minutes": (status.get("seconds") or 0) / 60,
        # Its text is read from its end, as it was while the session ran.
        "from_end": True,
    }


def past_line(session: dict[str, Any]) -> str:
    """Say one of the last sessions in a line: when, for how long, its title.

    Args:
        session: One of :func:`live.past_sessions`.

    Returns:
        ``29 Dec 04:12 · 23 min · The title``; without the title where the
        session has none (its file is named by the same date).
    """
    created = str(session.get("created_at") or "")
    try:
        at = datetime.strptime(created, "%Y-%m-%d %H:%M:%S")
        when = f"{at.day} {at:%b %H:%M}"
    except ValueError:
        when = created
    parts = [when, _span((session.get("minutes") or 0) * 60)]
    title = " ".join(str(session.get("title") or "").split())
    if title:
        parts.append(title)
    return " · ".join(part for part in parts if part)


def small_buttons(mark: bool) -> dict[str, int]:
    """Return the small buttons the window draws, with how wide each is.

    Wide enough for whatever each one says ("Nothing yet"; Pause and Resume
    are signs), so the others do not move when its words change.

    Args:
        mark: Whether Settings gives the window a Mark button.

    Returns:
        Each button's label (Pause stands for Resume too, Copy all for Copy
        part, the opening arrow for the shutting one) and its width in
        characters. All of them stand in the short row that is always
        there, from the left: Mark, Copy all, the one that opens the
        transcript, Pause (the owner, 2026-12-07 23:50: Copy all "in the
        row, between Transcript and the loudness"). The arrow's button is
        twice as wide as Pause: it is the one reached for most in a call
        (the owner, 2026-12-29: "enlarge the button that folds the
        transcript"; as wide as Pause for a day, 12 with the word on it).
    """
    widths = {BUTTON_PAUSE: 4, BUTTON_MARK: 7, BUTTON_COPY: 10, BUTTON_OPEN: 8}
    if not mark:
        del widths[BUTTON_MARK]
    return widths


def face(label: str) -> str:
    """Return what a button shows for its label: a sign for some, else the label."""
    return _FACES.get(label, label)


def brief(shown: View) -> str:
    """Return a view's title as the short row says it.

    Args:
        shown: What the window shows.

    Returns:
        Only for how long, while a session runs (the dot's colour, the pause
        sign and the line under the row say the rest); "0:00" before a
        session is up, so the row is as wide then as it will be (the line
        under it says that it connects); after it is over, how it ended
        without "Live transcript" before it ("Ended · 8:32").
    """
    if shown.over:
        return shown.title.removeprefix(_TITLE_LEAD).capitalize()
    if shown.tone == TONE_WAITING:
        return TITLE_CONNECTING
    return shown.title.rsplit(" · ", 1)[-1]


def shows_line(shown: View) -> bool:
    """Say whether the line under the short row is there for a view.

    Args:
        shown: What the window shows.

    Returns:
        False while a session simply listens: the newest words are in the
        transcript the row's button opens, and the row is to stay short.
        True whenever the line says what is the matter (connecting, paused,
        a warning, the last words being finished, how it ended). While no
        session runs, only when a start is on its way or has failed.
    """
    if shown.tone == TONE_READY:
        return bool(shown.line)
    return shown.tone != TONE_LISTENING or not shown.button


def _rgb(colour: str) -> tuple[int, int, int]:
    """Return a ``#rrggbb`` colour as its three numbers."""
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _share(x: int, y: int, width: int, height: int, radius: int) -> float:
    """Return how much of a pixel lies in a rounded rectangle at the origin."""
    if not (0 <= x < width and 0 <= y < height):
        return 0.0
    across = radius if x < radius else width - radius if x >= width - radius else None
    down = radius if y < radius else height - radius if y >= height - radius else None
    if across is None or down is None:
        return 1.0
    steps = [(step + 0.5) / _ROUND_SAMPLES for step in range(_ROUND_SAMPLES)]
    inside = sum(
        (x + right - across) ** 2 + (y + low - down) ** 2 <= radius * radius
        for right in steps
        for low in steps
    )
    return inside / len(steps) ** 2


def rounded(
    width: int, height: int, radius: int, fill: str, around: str, edge: str = ""
) -> list[list[str]]:
    """Return the picture of a rectangle with rounded corners, pixel by pixel.

    Tk draws square buttons and unsmoothed curves; a button of this window is
    this picture with its words over it.

    Args:
        width: The picture's width in pixels.
        height: Its height.
        radius: The radius of its corners.
        fill: The rectangle's colour, as ``#rrggbb``.
        around: The colour outside its corners (what it stands on).
        edge: The colour of a line one pixel wide around it; none when empty.

    Returns:
        The picture's rows of colours, a corner's pixels mixed by how much of
        each lies inside.
    """
    shades = (_rgb(around), _rgb(edge or fill), _rgb(fill))
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            outer = _share(x, y, width, height, radius)
            inner = min(
                outer, _share(x - 1, y - 1, width - 2, height - 2, max(radius - 1, 0))
            )
            parts = (1 - outer, outer - inner, inner)
            weighed = list(zip(parts, shades, strict=True))
            mixed = (
                round(sum(part * shade[which] for part, shade in weighed))
                for which in range(3)
            )
            row.append("#" + "".join(f"{value:02x}" for value in mixed))
        rows.append(row)
    return rows


def _sign_tall(height: int) -> int:
    """Return how high a sign is in a button of a height, in pixels."""
    tall = max(4, round(height * _SIGN_SHARE))
    return tall + (height - tall) % 2


def _smooth(width: int, height: int, inside: Any) -> list[list[float]]:
    """Return how much of each pixel lies in a shape, from a few points in it."""
    steps = [(step + 0.5) / _ROUND_SAMPLES for step in range(_ROUND_SAMPLES)]
    return [
        [
            sum(inside(x + right, y + low) for right in steps for low in steps)
            / len(steps) ** 2
            for x in range(width)
        ]
        for y in range(height)
    ]


def beside(wide: int, words: int, space: int, height: int) -> tuple[int, float]:
    """Decide where an arrow goes beside the words of a button.

    The words lie in the middle of the button, and the arrow is drawn into
    its picture: spaces after the words move them left by as much as the
    arrow takes, so that the two together are in the middle.

    Args:
        wide: The button's width in pixels.
        words: How wide its words are.
        space: How wide a space is in its font.
        height: The button's height.

    Returns:
        How many spaces follow the words, and where the arrow's middle is,
        in pixels from the button's left side.
    """
    tall = _sign_tall(height)
    arrow, gap = tall * _ARROW_WIDE, tall * _ARROW_GAP
    spaces = max(1, round((gap + arrow) / max(space, 1)))
    end = (wide + words - spaces * space) / 2
    return spaces, end + gap + arrow / 2


def sign(
    name: str, width: int, height: int, middle: float | None = None
) -> list[list[float]]:
    """Return how much of each pixel of a button a sign covers.

    Args:
        name: One of the signs of the row's buttons: pause (two bars), go on
            (a triangle), stop (a square), the menu (three dots one over the
            other), an arrow down or up (two lines that meet).
        width: The button's width in pixels.
        height: Its height.
        middle: Where the middle of an arrow beside words is, from the
            button's left side (see `beside`). Not given, the arrow stands
            alone: a large one in the button's middle. The other signs are
            always in the middle.

    Returns:
        The button's rows; in each, from 0 for a pixel the sign leaves alone
        to 1 for one it covers. The bars, the square, the dots and an arrow
        alone are as far from the left as from the right and from the top
        as from the bottom, to the pixel; the triangle stands a little to
        the right, where the eye takes its middle to be; an arrow beside
        words a little under the middle, where the middle of the letters is.
    """
    tall = _sign_tall(height)
    top = (height - tall) // 2
    if name in _ARROWS:
        if middle is None:
            across, down = width / 2, height / 2
            shares = (_ARROW_ALONE_WIDE, _ARROW_ALONE_HIGH, _ARROW_ALONE_LINE)
        else:
            across, down = middle, height / 2 + tall * _ARROW_LOW
            shares = (_ARROW_WIDE, _ARROW_HIGH, _ARROW_LINE)
        half, high = tall * shares[0] / 2, tall * shares[1] / 2
        line = max(1.3, tall * shares[2]) / 2
        tip = down + _ARROWS[name] * high
        ends = down - _ARROWS[name] * high

        def near(x: float, y: float) -> bool:
            # Within half the line's width of either of the two lines.
            for start in (across - half, across + half):
                run, rise = across - start, tip - ends
                along = (x - start) * run + (y - ends) * rise
                along = max(0.0, min(1.0, along / (run * run + rise * rise)))
                at = (start + along * run, ends + along * rise)
                if (x - at[0]) ** 2 + (y - at[1]) ** 2 <= line * line:
                    return True
            return False

        return _smooth(width, height, near)
    if name == _FACES[BUTTON_MENU]:
        radius = max(1.2, tall * _DOT_RADIUS)
        # Never so near that two dots run into one.
        apart = max(round(tall * _DOT_APART), math.ceil(2 * radius) + 2)

        def dotted(x: float, y: float) -> bool:
            return any(
                (x - width / 2) ** 2 + (y - height / 2 - step * apart) ** 2
                <= radius * radius
                for step in (-1, 0, 1)
            )

        return _smooth(width, height, dotted)
    if name == _FACES[BUTTON_RESUME]:
        wide = tall * _GO_ON_WIDE
        left = (width - wide) / 2 + wide * _GO_ON_RIGHT
        steps = [(step + 0.5) / _ROUND_SAMPLES for step in range(_ROUND_SAMPLES)]

        def share(x: int, y: int) -> float:
            inside = sum(
                0 <= x + right - left <= wide
                and abs(y + low - height / 2)
                <= tall / 2 * (1 - (x + right - left) / wide)
                for right in steps
                for low in steps
            )
            return inside / len(steps) ** 2

        return [[share(x, y) for x in range(width)] for y in range(height)]
    if name == _FACES[BUTTON_PAUSE]:
        bar = max(2, round(tall * _PAUSE_BAR))
        gap = max(2, round(tall * _PAUSE_GAP))
        gap += (width - 2 * bar - gap) % 2
        left = (width - 2 * bar - gap) // 2
        spans = [(left, left + bar), (left + bar + gap, left + 2 * bar + gap)]
    else:
        wide = tall + (width - tall) % 2
        spans = [((width - wide) // 2, (width + wide) // 2)]
    return [
        [
            float(top <= y < top + tall and any(a <= x < b for a, b in spans))
            for x in range(width)
        ]
        for y in range(height)
    ]


def signed(
    rows: list[list[str]], name: str, colour: str, middle: float | None = None
) -> list[list[str]]:
    """Return a button's picture with a sign drawn into it.

    Args:
        rows: The picture (see `rounded`).
        name: The sign (see `sign`).
        colour: The sign's colour, as ``#rrggbb``.
        middle: Where an arrow's middle is (see `sign`).

    Returns:
        The picture's rows, the sign's pixels in its colour and those it
        covers in part mixed.
    """
    over = _rgb(colour)

    def mixed(under: str, share: float) -> str:
        if not share:
            return under
        both = zip(_rgb(under), over, strict=True)
        return "#" + "".join(f"{round(b + (o - b) * share):02x}" for b, o in both)

    cover = sign(name, len(rows[0]), len(rows), middle)
    return [
        [mixed(shade, share) for shade, share in zip(row, shares, strict=True)]
        for row, shares in zip(rows, cover, strict=True)
    ]


def from_corner(stored: str | None, width: int) -> str | None:
    """Return a kept upper right corner as the place of the upper left one.

    Args:
        stored: The window's upper right corner as ``"x,y"``; ``None`` or
            anything else when none is kept.
        width: How wide the window is now.

    Returns:
        ``"x,y"`` of its upper left corner, as `placed_at` reads it; ``None``
        when no corner is kept.
    """
    try:
        right, top = (int(part) for part in (stored or "").split(","))
    except ValueError:
        return None
    return f"{right - width},{top}"


def opened_at(
    corner: tuple[int, int], size: tuple[int, int], desktop: tuple[int, int, int, int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Decide where a window goes so that its upper right corner stays.

    The row's buttons and ✕ are at the right: the window grows to the left
    and down when the transcript opens, and they stay under the mouse.

    Args:
        corner: The window's upper right corner.
        size: Its new width and height.
        desktop: All screens together: left, top, right, bottom.

    Returns:
        Its upper left corner, and by how much it had to be moved left and up
        to keep all of it on the screens (negative: right, or down); 0 and 0
        where the corner could stay.
    """
    left, top, right, bottom = desktop
    x, y = corner[0] - size[0], corner[1]
    fits = (
        max(left, min(x, right - size[0])),
        max(top, min(y, bottom - size[1])),
    )
    return fits, (x - fits[0], y - fits[1])


def popup_at(
    pointer: tuple[int, int], size: tuple[int, int], desktop: tuple[int, int, int, int]
) -> tuple[int, int]:
    """Decide where the menu opens: under the mouse, all of it on the screens.

    Args:
        pointer: Where the mouse is.
        size: The menu's width and height.
        desktop: All screens together: left, top, right, bottom.

    Returns:
        The menu's upper left corner: a little up and left of the mouse, so
        the mouse is in the menu from the start (it closes once the mouse
        has left it); over the mouse where there is no room under it.
    """
    left, top, right, bottom = desktop
    x = max(left, min(pointer[0] - _MENU_LAP, right - size[0]))
    y = pointer[1] - _MENU_LAP
    if y + size[1] > bottom:
        y = pointer[1] + _MENU_LAP - size[1]
    return x, max(top, y)


def popup_under(
    box: tuple[int, int, int, int],
    size: tuple[int, int],
    desktop: tuple[int, int, int, int],
    gap: int,
) -> tuple[int, int]:
    """Decide where the menu opens when its button, the three dots, is clicked.

    Args:
        box: Where the button is: left, top, right, bottom.
        size: The menu's width and height.
        desktop: All screens together: left, top, right, bottom.
        gap: How far from the button, in pixels.

    Returns:
        The menu's upper left corner: under the button, its left side in
        line with the button's, as a menu drops from a button at the left
        end of a row (the dots stood at the right end until 2026-12-28, and
        the right sides were in line); over the button where there is no
        room under it. All of it on the screens.
    """
    left, top, right, bottom = desktop
    x = max(left, min(box[0], right - size[0]))
    y = box[3] + gap
    if y + size[1] > bottom:
        y = box[1] - gap - size[1]
    return x, max(top, y)


def menu_lines(
    private: bool, mark: bool, key: str, running: bool, stays: bool = False
) -> list[tuple[str, str, bool]]:
    """Return what the window's menu offers.

    Args:
        private: Whether the window is left out of screen captures now.
        mark: Whether it has a Mark button now.
        key: The shortcut that hides and shows it, as it is written; empty
            when there is none, or Windows did not take it.
        running: Whether the session still runs.
        stays: Whether this is the window that stands with the app.

    Returns:
        A line each: what it says, what stands beside it (the shortcut), and
        whether it is a switch that is on. The first two are what Settings
        holds too (the owner, 2026-12-07 23:50: "some options from the
        settings directly here from the menu"); then hiding the window, or
        closing it where nothing would bring it back; then its size and
        place as they were at first. The window that stands with the app
        offers both: hidden it comes back with the shortcut, closed with
        the Live tab's button or the next start of the app.
    """
    leave = [(MENU_HIDE, key, False) if key and running else (MENU_CLOSE, "", False)]
    if stays:
        leave = [(MENU_HIDE, key, False)] if key else []
        leave.append((MENU_CLOSE, "", False))
    return [
        (MENU_PRIVATE, "", private),
        (MENU_MARK, "", mark),
        *leave,
        (MENU_RESET, "", False),
    ]


def close_hint(key: str, running: bool, stays: bool = False) -> str:
    """Return what the window says of ✕ when the mouse rests on it.

    Args:
        key: The shortcut that hides and shows the window; empty for none.
        running: Whether the session still runs.
        stays: Whether this is the window that stands with the app.

    Returns:
        That the shortcut shows the window again, where it is only hidden,
        and that the Live tab does too (its "Show the small window"); else
        that it closes (the session goes on). The window that stands with
        the app says the same whether a session runs or not.
    """
    if stays and not key:
        return "Close the window · the Live tab opens it again"
    if not running and not stays:
        return "Close"
    if key:
        return f"Hide · {key} or the Live tab shows it again"
    return "Close the window · the session goes on"


def sized(
    stored: str | None,
    natural: tuple[int, int],
    least: tuple[int, int],
    most: tuple[int, int],
) -> tuple[int, int]:
    """Decide how large the window with the opened transcript is.

    Args:
        stored: What it was pulled to with the mouse last, as
            ``"width,height"``; ``None`` or anything else when not known.
        natural: The size it has when nothing is kept: as wide as its row
            (or as it was pulled in this session), as high as its parts ask.
        least: The smallest it can be: its short row's width, and a few lines
            of the transcript.
        most: The largest: all screens together.

    Returns:
        The natural width with the stored height (the natural height when
        none is kept), neither smaller than the least nor larger than the
        most. The stored width is not taken back: the window comes up as
        wide as its row every time, with no empty room beside the buttons
        (the owner, 2026-12-28; a kept width under the width the row has
        while a session connects had left the window that wide for good).
    """
    try:
        _, height = (int(part) for part in (stored or "").split(","))
    except ValueError:
        height = natural[1]
    return fitted((natural[0], height), least, most)


def fitted(
    size: tuple[int, int], least: tuple[int, int], most: tuple[int, int]
) -> tuple[int, int]:
    """Return a size kept between the least and the most, the least winning."""
    return (
        max(min(size[0], most[0]), least[0]),
        max(min(size[1], most[1]), least[1]),
    )


def has_mark() -> bool:
    """Say whether Settings gives the window a Mark button.

    Returns:
        What was chosen; False when it cannot be read, as when nothing was
        chosen (the button is off until Settings switches it on).
    """
    try:
        return live.chosen_settings().window_mark
    except Exception:
        logger.exception("Whether the window has Mark could not be read")
        return False


def is_private() -> bool:
    """Say whether the window is to be left out of screenshots and screen sharing.

    Returns:
        What was chosen; True when it cannot be read: the words of a meeting
        are in the window, so the doubt goes to not showing them.
    """
    try:
        return live.chosen_settings().window_private
    except Exception:
        logger.exception("Whether the window is left out of captures was not read")
        return True


def shortcut() -> hotkey.Hotkey | None:
    """Return the shortcut that hides and shows the window, if there is one.

    Returns:
        What Settings holds, else the app's own; ``None`` when Settings says
        none, or when it cannot be read.
    """
    try:
        return hotkey.parse(live.chosen_settings().window_hotkey)
    except Exception:
        logger.exception("The window's shortcut could not be read")
        return None


# A paragraph's beginning in the transcript: its time and, where the sides
# are told apart, whose it is.
_BEGINNING = re.compile(
    r"(?m)^(\((?:\d+:)?\d+:\d\d\))(?: ("
    + "|".join(re.escape(label) for label in LIVE_WHO_LABELS.values())
    + r"):)?"
)
_WHO_OF_LABEL = {label: who for who, label in LIVE_WHO_LABELS.items()}


def styled(text: str) -> list[tuple[str, str]]:
    """Cut a piece of the transcript into stretches by how the window colours them.

    Args:
        text: Some of the transcript, from the beginning of a line or from
            where a paragraph is continued.

    Returns:
        The stretches in order, each with its style: ``STYLE_TIME`` for a
        paragraph's time, a key of :data:`config.LIVE_WHO_LABELS` for its
        side's label, and empty for everything else. Joined, the stretches
        are the text.
    """
    stretches: list[tuple[str, str]] = []
    done = 0
    for found in _BEGINNING.finditer(text):
        if found.start() > done:
            stretches.append((text[done : found.start()], ""))
        stretches.append((found.group(1), STYLE_TIME))
        done = found.end(1)
        if found.group(2):
            stretches.append((" ", ""))
            stretches.append((f"{found.group(2)}:", _WHO_OF_LABEL[found.group(2)]))
            done = found.end()
    if done < len(text):
        stretches.append((text[done:], ""))
    return stretches


def grown(shown: str, text: str) -> str | None:
    """Return what a transcript has gained since the window last showed it.

    Args:
        shown: The transcript as it is in the window.
        text: The transcript as it is in its file now.

    Returns:
        The new end, to be added (empty when nothing is new); ``None`` when
        the file is not the shown text with more behind it (another
        session's file), so that everything is to be shown anew.
    """
    return text[len(shown) :] if text.startswith(shown) else None


def belongs(status: dict[str, Any], session: int | None) -> bool | None:
    """Say whether a status is that of the session a window is for.

    Args:
        status: What was read; empty when nothing could be read.
        session: The process id of the window's session.

    Returns:
        True or False; ``None`` when the status does not say whose it is (it
        could not be read this instant, or no session has written one yet).
    """
    writer = status.get("pid")
    return None if writer is None else writer == session


def show(session: int | None) -> bool:
    """Bring the small window back on the screen, from another process.

    For the Live tab's "Show the small window": ✕ and the shortcut hide the
    window, and whoever does not remember the shortcut had no way back short
    of stopping the session (the owner, 2026-12-28: "I practically lose that
    window and can never use it again"). A window that lives is asked to show
    itself and does so at its next look; where none lives (closed, never
    started, switched off in Settings) one is started.

    Args:
        session: The running session's process id, as its status says it;
            ``None`` while no session runs (the window that stands with the
            app is then the one to show).

    Returns:
        False only when no window lives and a new one could not be started.
    """
    if session is None or live.window_is_up(None):
        return stand()
    if live.window_is_up(session):
        live.request_window(session)
        return True
    return start(session)


def stand() -> bool:
    """Open the window that stands with the app, or ask it back on the screen.

    It offers Start while no session runs and shows every session that does,
    however it was started. One that lives already, shown or hidden, is asked
    to show itself.

    Returns:
        False only when none lives and a new one could not be started.
    """
    if live.window_is_up(None):
        live.request_window(None)
        return True
    return _open("--stay")


def with_the_app() -> bool:
    """Open the standing window as the app starts, where Settings asks for it.

    Returns:
        True when the window is there, or on its way. False where Settings
        switched it off, where it could not be started, and where sessions
        cannot run at all (the sound capture is Windows').
    """
    if not _WINDOWS or not live.chosen_settings().window_stay:
        return False
    return stand()


def start_session() -> str | None:
    """Start a live session as the Live tab's Start does, with what Settings keeps.

    What Start in the standing window calls: the languages, the names and
    terms, the delay, the labels for who spoke, the quiet minutes and the
    pause that ends a paragraph are those the Live tab's Settings box keeps;
    the microphone is listened to (the page's box for it holds for the page
    only). No window is asked for: the one that stands shows the session.

    Returns:
        ``None`` once the session is up; otherwise what stopped it from
        starting (see :func:`live.start_detached`).
    """
    chosen = live.chosen_settings()
    return live.start_process(
        None,
        chosen.languages,
        chosen.keywords,
        True,
        chosen.delay,
        chosen.who,
        chosen.quiet_stop_minutes,
        False,
        chosen.paragraph_pause,
    )


def start(session: int | None = None) -> bool:
    """Open the window for a session.

    Where the window that stands with the app lives, it is the one that
    shows the session: it is asked back on the screen and no other is opened.

    Args:
        session: The session's process id; not given, the session is the one
            this process is about to run.

    Returns:
        False when the window's process could not be started; the session
        goes on without it.
    """
    if live.window_is_up(None):
        live.request_window(None)
        return True
    return _open(str(os.getpid() if session is None else session))


def _open(argument: str) -> bool:
    """Start the window's process.

    Args:
        argument: A session's process id, or ``--stay`` for the window that
            stands with the app.

    Returns:
        False when the process could not be started.
    """
    command = [sys.executable, str(BASE_DIR / "live_window.py"), argument]
    # No console window, and a process group of its own: Ctrl+C in the
    # session's terminal ends the session, which the window then shows.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    try:
        subprocess.Popen(
            command,
            cwd=BASE_DIR,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
    except OSError as exc:
        logger.warning("The live transcript's window could not be opened: %s", exc)
        return False
    return True


def _user32() -> Any | None:
    """Return Windows' window functions, typed for 64-bit handles; else ``None``."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    return user32


def window_in_front() -> int | None:
    """Return the window that has the keyboard now (Windows); else ``None``."""
    user32 = _user32()
    return user32.GetForegroundWindow() if user32 else None


def leave_the_keyboard(root: Any, front: int | None) -> bool:
    """Give the keyboard back to whoever had it, and never take it on a click.

    A window that appears in the middle of a call must not swallow what is
    being typed into the call's chat (tried: a Tk window takes the keyboard
    when it is shown).

    Args:
        root: The Tk window, already on the screen.
        front: The window that had the keyboard before this one was shown.

    Returns:
        True when the keyboard was this window's and was given back.
    """
    user32 = _user32()
    if user32 is None:
        return False
    top = user32.GetAncestor(root.winfo_id(), _GA_ROOT)
    style = user32.GetWindowLongPtrW(top, _GWL_EXSTYLE)
    user32.SetWindowLongPtrW(top, _GWL_EXSTYLE, style | _WS_EX_NOACTIVATE)
    if front and front != top and user32.GetForegroundWindow() == top:
        return bool(user32.SetForegroundWindow(front))
    return False


def _sharp_text() -> None:
    """Tell Windows this process draws at the screen's own resolution.

    Without it a Tk window is drawn small and stretched on a screen scaled
    to 125 % or more, and its text is blurred. Before the first window.
    """
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        logger.debug("The window's sharpness could not be set")


def leave_screen_capture(root: Any, leave: bool = True) -> bool:
    """Leave a Tk window out of screen captures and screen sharing, or let it in.

    The words of the meeting are in it; whoever shares a screen in that
    meeting shows the others everything else on it. Let in again, it can be
    put into a screenshot (Settings, "Keep the small window out of
    screenshots and screen sharing").

    Args:
        root: The Tk window, already on the screen.
        leave: Leave it out; False to show it in captures like any window.

    Returns:
        False where that is not possible (not Windows, or a Windows before
        10 version 2004); the window is then shared like any other.
    """
    user32 = _user32()
    if user32 is None:
        return False
    top = user32.GetAncestor(root.winfo_id(), _GA_ROOT)
    affinity = _WDA_EXCLUDEFROMCAPTURE if leave else _WDA_NONE
    return bool(user32.SetWindowDisplayAffinity(top, affinity))


def round_corners(root: Any, line: str) -> bool:
    """Round a Tk window's corners and draw a thin line around it (Windows 11).

    Args:
        root: The Tk window.
        line: The colour of the line, as ``#rrggbb``.

    Returns:
        False where Windows cannot do that (not Windows, or a Windows before
        11); the window then keeps its square corners.
    """
    user32 = _user32()
    if user32 is None:
        return False
    import ctypes
    from ctypes import wintypes

    try:
        attribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
    except (AttributeError, OSError):
        return False
    attribute.argtypes = [
        wintypes.HWND,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    top = user32.GetAncestor(root.winfo_id(), _GA_ROOT)
    how = ctypes.c_int(_DWMWCP_ROUND)
    if attribute(
        top, _DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(how), ctypes.sizeof(how)
    ):
        return False
    red, green, blue = _rgb(line)
    colour = wintypes.DWORD(blue << 16 | green << 8 | red)
    attribute(top, _DWMWA_BORDER_COLOR, ctypes.byref(colour), ctypes.sizeof(colour))
    return True


def watch_the_wheel(widget: Any, turned: Any) -> Any | None:
    """Tell of every turn of the mouse wheel over a widget (Windows).

    Tk does not: it gives the wheel to whichever of its widgets has the
    keyboard, and this window never takes the keyboard (tried 2026-12-07: a
    wheel message sent to the opened text was dropped). So the widget's own
    window procedure is wrapped: the wheel's messages are taken here, and
    every other message is passed on to Tk as before.

    Args:
        widget: The Tk widget.
        turned: Called with how far the wheel was turned (120 a notch, away
            from the user positive). It is called while Windows delivers
            the message, in the middle of whatever Tk is doing: it must not
            call Tk, only note the turn.

    Returns:
        What must be kept for as long as the widget lives (the procedure
        Windows now calls); ``None`` where there is no Windows.
    """
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    result = ctypes.c_ssize_t
    procedure = ctypes.WINFUNCTYPE(
        result, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    )
    user32.GetWindowLongPtrW.restype = ctypes.c_void_p
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetWindowLongPtrW.restype = ctypes.c_void_p
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
    user32.CallWindowProcW.restype = result
    user32.CallWindowProcW.argtypes = [
        ctypes.c_void_p,
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    window = widget.winfo_id()
    before = user32.GetWindowLongPtrW(window, _GWLP_WNDPROC)
    if not before:
        return None

    def take(handle: int, message: int, wparam: int, lparam: int) -> int:
        if message == _WM_MOUSEWHEEL:
            try:
                # The turn is the upper half of the first number, signed.
                turned(ctypes.c_short((wparam >> 16) & 0xFFFF).value)
            except Exception:
                logger.exception("A turn of the wheel could not be noted")
            return 0
        return user32.CallWindowProcW(before, handle, message, wparam, lparam)

    wrapped = procedure(take)
    user32.SetWindowLongPtrW(
        window, _GWLP_WNDPROC, ctypes.cast(wrapped, ctypes.c_void_p)
    )
    return wrapped


class Shortcut:
    """Waits for a shortcut that is pressed in any program (Windows).

    Windows sends the message for it to the thread that registered it, so
    the waiting has a thread of its own and the window asks it now and then
    how often the shortcut was pressed (:meth:`pressed`): Tk is not to be
    touched from another thread.

    Attributes:
        key: The shortcut.
        registered: Windows took it. False before :meth:`start`, where there
            is no Windows, and when another program holds the same keys.
    """

    def __init__(self, key: hotkey.Hotkey) -> None:
        """Take a shortcut; nothing is asked of Windows yet.

        Args:
            key: The shortcut to wait for.
        """
        self.key = key
        self.registered = False
        self._presses: queue.SimpleQueue[int] = queue.SimpleQueue()
        self._ready = threading.Event()
        self._thread_id = 0
        self._thread = threading.Thread(
            target=self._listen, name="live-window-shortcut", daemon=True
        )

    def start(self) -> bool:
        """Register the shortcut and begin to wait for it.

        Returns:
            Whether Windows took it (``registered``).
        """
        if sys.platform != "win32":
            return False
        self._thread.start()
        self._ready.wait(_SHORTCUT_START_SECONDS)
        return self.registered

    def pressed(self) -> int:
        """Return how often the shortcut was pressed since this was last asked."""
        count = 0
        while True:
            try:
                self._presses.get_nowait()
            except queue.Empty:
                return count
            count += 1

    def stop(self) -> None:
        """Give the shortcut back to Windows and end the waiting."""
        if self._thread_id:
            import ctypes

            ctypes.windll.user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)

    def _listen(self) -> None:
        """Register the shortcut in this thread and count its presses until stopped."""
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.RegisterHotKey.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
        ]
        message = wintypes.MSG()
        # Asked for once, so that this thread has a queue to be told to stop
        # through before the first message is waited for.
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        self.registered = bool(
            user32.RegisterHotKey(
                None, _HOTKEY_ID, self.key.modifiers | _MOD_NOREPEAT, self.key.key
            )
        )
        self._ready.set()
        if not self.registered:
            return
        try:
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == _WM_HOTKEY:
                    self._presses.put(1)
        finally:
            user32.UnregisterHotKey(None, _HOTKEY_ID)


def _work_area(root: Any) -> tuple[int, int, int, int]:
    """Return the main screen without the taskbar: left, top, right, bottom."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        area = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(
            _SPI_GETWORKAREA, 0, ctypes.byref(area), 0
        ):
            return area.left, area.top, area.right, area.bottom
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def _desktop(root: Any) -> tuple[int, int, int, int]:
    """Return all screens together: left, top, right, bottom."""
    if sys.platform == "win32":
        import ctypes

        left, top, width, height = (
            ctypes.windll.user32.GetSystemMetrics(index) for index in _SM_VIRTUAL_SCREEN
        )
        if width and height:
            return left, top, left + width, top + height
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def to_clipboard(root: Any, text: str) -> bool:
    """Put text on the clipboard so that it is still there once this window is gone.

    Through Windows itself, not through Tk: what Tk puts on the clipboard goes
    with its process (tried 2026-12-06: the button said "Copied", and eight
    seconds after Stop, when the window had closed, the clipboard was empty).

    Args:
        root: The Tk window.
        text: What to copy.

    Returns:
        False when the clipboard would not take it (another program holds it).
    """
    if sys.platform != "win32":
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        return True
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    kernel.GlobalAlloc.restype = wintypes.HANDLE
    kernel.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel.GlobalLock.restype = ctypes.c_void_p
    kernel.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel.GlobalUnlock.argtypes = [wintypes.HANDLE]
    kernel.GlobalFree.argtypes = [wintypes.HANDLE]
    # Windows' own line ends, as a program that pastes plain text expects them.
    lines = text.replace("\r\n", "\n").replace("\n", "\r\n")
    data = lines.encode("utf-16-le") + b"\x00\x00"
    handle = kernel.GlobalAlloc(_GMEM_MOVEABLE, len(data))
    pointer = kernel.GlobalLock(handle) if handle else None
    if not pointer:
        return False
    ctypes.memmove(pointer, data, len(data))
    kernel.GlobalUnlock(handle)
    for _ in range(_CLIPBOARD_TRIES):
        # Another program may hold the clipboard for an instant.
        if user32.OpenClipboard(None):
            break
        time.sleep(_CLIPBOARD_RETRY_SECONDS)
    else:
        kernel.GlobalFree(handle)
        return False
    try:
        user32.EmptyClipboard()
        # Taken, the memory is Windows' own from here on.
        taken = bool(user32.SetClipboardData(_CF_UNICODETEXT, handle))
    finally:
        user32.CloseClipboard()
    if not taken:
        kernel.GlobalFree(handle)
    return taken


def placed_at(
    stored: str | None,
    size: tuple[int, int],
    work: tuple[int, int, int, int],
    desktop: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Decide where the window's top left corner goes.

    Args:
        stored: Where it was dragged to last, as ``"x,y"``; ``None`` or
            anything else when that is not known.
        size: The window's width and height.
        work: The main screen without the taskbar: left, top, right, bottom.
        desktop: All screens together, the same way.

    Returns:
        The stored place when the whole window is still on a screen (a
        monitor may have been unplugged since); else the lower right corner
        of the main screen, over the taskbar.
    """
    width, height = size
    try:
        x, y = (int(part) for part in (stored or "").split(","))
    except ValueError:
        x = y = None
    left, top, right, bottom = desktop
    if x is not None and left <= x <= right - width and top <= y <= bottom - height:
        return x, y
    return (
        work[2] - width - LIVE_WINDOW_MARGIN,
        work[3] - height - LIVE_WINDOW_MARGIN,
    )


def thumb(first: float, last: float, height: int, least: int) -> tuple[int, int] | None:
    """Decide where a scrollbar's thumb stands.

    Args:
        first: The share of the text above what is shown (0 to 1).
        last: The share up to the end of what is shown.
        height: The scrollbar's height in pixels.
        least: The shortest a thumb is drawn.

    Returns:
        The thumb's top and its length in pixels; ``None`` when all of the
        text is shown, or there is no room for a thumb.
    """
    shown = last - first
    if shown >= 1 or height <= least:
        return None
    length = max(least, round(shown * height))
    return round(first / (1 - shown) * (height - length)), length


def scrolled_to(top: float, length: int, height: int, shown: float) -> float:
    """Return where a text is moved to by a thumb dragged to a place.

    Args:
        top: Where the thumb's top was dragged to, in pixels.
        length: The thumb's length.
        height: The scrollbar's height.
        shown: The share of the text that is shown at a time.

    Returns:
        The share of the text above what is shown then, from 0 (its
        beginning) to ``1 - shown`` (its end).
    """
    room = height - length
    if room <= 0:
        return 0.0
    return min(max(top / room, 0.0), 1.0) * (1 - shown)


class _Scroll:
    """A thin scrollbar with a round thumb and no arrows, drawn on a canvas.

    Tk's own scrollbar, and ttk's, are wide and square (the owner,
    2026-12-07, with a picture of the one in Claude's app: "like this, not
    as you made it"). The thumb is dragged; a click above or under it turns
    a page.

    Attributes:
        widget: The canvas, to be placed beside the text.
    """

    def __init__(self, tk: Any, parent: Any, width: int, command: Any) -> None:
        """Make the scrollbar.

        Args:
            tk: The ``tkinter`` module.
            parent: Where it stands.
            width: Its width in pixels; the thumb is narrower.
            command: The text's ``yview``.
        """
        self._command = command
        self._span = (0.0, 1.0)
        # Where on the thumb the mouse holds it, while it does.
        self._held: float | None = None
        self._over = False
        self.widget = canvas = tk.Canvas(
            parent,
            width=width,
            bg=_TEXT_BACKGROUND,
            highlightthickness=0,
            bd=0,
            cursor="arrow",
        )
        self._width = width
        self._wide = max(3, width - 2 * max(1, width // 4))
        self._half = half = self._wide // 2
        # The thumb's round ends, as pictures (see `rounded`), in its own
        # colour and in the one it has under the mouse.
        self._caps: dict[str, list[Any]] = {}
        for colour in (_SCROLL, _SCROLL_HOVER):
            rows = rounded(self._wide, 2 * half, half, colour, _TEXT_BACKGROUND)
            self._caps[colour] = []
            for part in (rows[:half], rows[half:]):
                image = tk.PhotoImage(master=canvas, width=self._wide, height=half)
                image.put(" ".join("{" + " ".join(row) + "}" for row in part))
                self._caps[colour].append(image)
        canvas.bind("<Configure>", lambda _: self._draw())
        canvas.bind("<ButtonPress-1>", self._pressed)
        canvas.bind("<B1-Motion>", self._moved)
        canvas.bind("<ButtonRelease-1>", self._released)
        canvas.bind("<Enter>", lambda _: self._hover(True))
        canvas.bind("<Leave>", lambda _: self._hover(False))

    def set(self, first: str, last: str) -> None:
        """Take from the text which part of it is shown (its ``yscrollcommand``)."""
        self._span = (float(first), float(last))
        self._draw()

    def place(self) -> tuple[int, int] | None:
        """Return the thumb's top and length now; ``None`` when there is none."""
        return thumb(*self._span, self.widget.winfo_height(), 3 * self._wide)

    def _draw(self) -> None:
        """Draw the thumb where the text stands."""
        canvas = self.widget
        canvas.delete("all")
        place = self.place()
        if place is None:
            return
        top, length = place
        lit = self._over or self._held is not None
        colour = _SCROLL_HOVER if lit else _SCROLL
        upper, lower = self._caps[colour]
        left = (self._width - self._wide) // 2
        canvas.create_image(left, top, image=upper, anchor="nw")
        canvas.create_rectangle(
            left,
            top + self._half,
            left + self._wide,
            top + length - self._half,
            fill=colour,
            width=0,
        )
        canvas.create_image(left, top + length - self._half, image=lower, anchor="nw")

    def _pressed(self, event: Any) -> None:
        """Take hold of the thumb, or turn a page towards the click."""
        place = self.place()
        if place is None:
            return
        top, length = place
        if top <= event.y < top + length:
            self._held = event.y - top
            self._draw()
        else:
            self._command("scroll", -1 if event.y < top else 1, "pages")

    def _moved(self, event: Any) -> None:
        """Move the text with the thumb that is held."""
        place = self.place()
        if self._held is None or place is None:
            return
        first, last = self._span
        height = self.widget.winfo_height()
        self._command(
            "moveto",
            scrolled_to(event.y - self._held, place[1], height, last - first),
        )

    def _released(self, _: Any) -> None:
        """Let the thumb go."""
        self._held = None
        self._draw()

    def _hover(self, over: bool) -> None:
        """Lighten the thumb under the mouse."""
        self._over = over
        self._draw()


class _Popup:
    """A small window of the window's own: its menu, or a hint.

    Like the window it never has the keyboard, stays on top, and is left out
    of screen captures while the window is.

    Attributes:
        widget: The Tk window.
        box: Where it stands while it is shown (left, top, right, bottom);
            ``None`` while it is not.
    """

    def __init__(self, tk: Any, root: Any) -> None:
        """Make the window, not shown yet.

        Args:
            tk: The ``tkinter`` module.
            root: The window it belongs to.
        """
        self._tk = tk
        self.widget = top = tk.Toplevel(root)
        top.withdraw()
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        top.configure(bg=_BACKGROUND)
        self.box: tuple[int, int, int, int] | None = None

    def size(self) -> tuple[int, int]:
        """Return the width and the height its parts ask for."""
        self.widget.update_idletasks()
        return self.widget.winfo_reqwidth(), self.widget.winfo_reqheight()

    def show(self, x: int, y: int, private: bool) -> None:
        """Put it on the screen, without the keyboard.

        Args:
            x: Where its left side goes.
            y: Where its top goes.
            private: Leave it out of screen captures, as the window is.
        """
        top = self.widget
        width, height = self.size()
        front = window_in_front()
        top.geometry(f"+{x}+{y}")
        top.deiconify()
        top.lift()
        top.update_idletasks()
        if not round_corners(top, _FRAME):
            top.configure(highlightthickness=1, highlightbackground=_FRAME)
        leave_the_keyboard(top, front)
        leave_screen_capture(top, private)
        self.box = (x, y, x + width, y + height)

    def hide(self) -> None:
        """Take it off the screen."""
        if self.box:
            self.box = None
            self.widget.withdraw()


class _Hint(_Popup):
    """A few words about what the mouse rests on."""

    def __init__(self, tk: Any, root: Any, font: Any) -> None:
        """Make the hint, not shown yet."""
        super().__init__(tk, root)
        self._words = tk.Label(
            self.widget, bg=_BACKGROUND, fg=_TITLE, font=font, padx="5p", pady="3p"
        )
        self._words.pack()

    def say(self, words: str) -> None:
        """Set what it says."""
        self._words.configure(text=words)


class _Menu(_Popup):
    """The window's menu: a line for each thing it offers."""

    def __init__(self, tk: Any, root: Any, font: Any) -> None:
        """Make the menu, empty and not shown yet."""
        super().__init__(tk, root)
        self._font = font
        self._lines = tk.Frame(self.widget, bg=_BACKGROUND, padx="3p", pady="3p")
        self._lines.pack(fill="both", expand=True)
        self.rows: dict[str, Any] = {}

    def fill(self, lines: list[tuple[str, str, bool]], chosen: Any) -> None:
        """Write the menu's lines anew.

        Args:
            lines: What each says, what stands beside it, and whether it is
                a switch that is on (see `menu_lines`).
            chosen: Called with what a line says when it is clicked.
        """
        tk = self._tk
        for row in self._lines.winfo_children():
            row.destroy()
        self.rows = {}
        for words, beside, on in lines:
            row = tk.Frame(self._lines, bg=_BACKGROUND, cursor="hand2")
            row.pack(fill="x")
            look = {"bg": _BACKGROUND, "font": self._font, "pady": "3p"}
            parts = (
                tk.Label(row, text=_MENU_ON if on else "", fg=_TITLE, width=2, **look),
                tk.Label(row, text=words, fg=_TITLE, anchor="w", **look),
                tk.Label(row, text=beside, fg=_FAINT, anchor="e", padx="6p", **look),
            )
            parts[0].pack(side="left")
            parts[2].pack(side="right")
            parts[1].pack(side="left", fill="x", expand=True)
            self.rows[words] = row
            for part in (row, *parts):
                part.bind("<Button-1>", lambda _, words=words: chosen(words))
                part.bind("<Enter>", lambda _, row=row: self._shade(row, _SMALL_HOVER))
                part.bind("<Leave>", lambda _, row=row: self._shade(row, _BACKGROUND))

    @staticmethod
    def _shade(row: Any, colour: str) -> None:
        """Give a line and what is on it a colour (lighter under the mouse)."""
        with suppress(Exception):
            # A line that was just written anew is gone.
            row.configure(bg=colour)
            for part in row.winfo_children():
                part.configure(bg=colour)


class _Window:
    """The window on the screen: a short row, the transcript under it."""

    # One session's own window, unless `__init__` is told otherwise.
    _stays = False
    _idle = False
    _starting: float | None = None
    # How the session that was just over ended, said under the row with
    # Start: the words, whether it failed, whether it is news (it ended by
    # itself or failed, and stays until Start, ✕ or the shortcut), and since
    # when it has been there.
    _ended = ""
    _ended_failed = False
    _ended_news = False
    _ended_since = 0.0

    def __init__(
        self,
        tk: Any,
        session: int | None,
        alive: Any | None = None,
        stays: bool = False,
    ) -> None:
        """Build the window and take the first look.

        Args:
            tk: The ``tkinter`` module.
            session: The process id of the session this window is for;
                ``None`` for whichever session is running.
            alive: The file that says this session's window lives here, held
                already (see `main`); taken at the first look when not given.
            stays: This is the window that stands with the app: it offers
                Start while no session runs, shows every session that does,
                and goes back to its row with Start when one is over.
        """
        self._tk = tk
        self._session = session
        self._stays = stays
        # The standing window while no session is shown in it: the row with
        # Start. Since when a start is on its way, what its thread answered
        # (the thread touches nothing of Tk), and why the last one failed.
        self._idle = stays
        self._starting: float | None = None
        self._start_said: queue.Queue[str | None] = queue.Queue()
        self._problem = ""
        # Which of the last sessions is open under the row, with its text;
        # nothing while their list is. And what of them is drawn now.
        self._past: dict[str, Any] | None = None
        self._past_text = ""
        self._past_shown: tuple[Any, ...] | None = None
        self._opened = time.monotonic()
        self._known = False
        self._over_since: float | None = None
        self._asked = False
        self._beat = 0
        self._grip = (0, 0)
        # The parts the window is dragged by, and whether the mouse went down
        # on one of them: a drag over the opened text selects, it does not
        # move, and a binding on the window itself would hear of every press
        # in it.
        self._grips: tuple[Any, ...] = ()
        self._held = False
        # Taken off the screen with the shortcut or ✕ (the session goes on,
        # and so does this process, to be shown again).
        self._hidden = False
        # The file that says this session's window lives here, held for as
        # long as the process does: the page asks a window that lives to
        # show itself, and starts one where none does (`show`).
        self._alive = alive
        # Whether Windows was last told to leave the window out of captures.
        self._private: bool | None = None
        # The whole transcript under the short row: whether it is open, what
        # of the file and of the unfinished words is in it, and by how much
        # the window was moved left and up to keep it on the screen.
        self._open = False
        self._text_shown = ""
        self._tail_shown = ""
        self._moved = (0, 0)
        # Where the window's upper left corner is (Tk says where a window is
        # only once it has drawn it there), and how wide its row is: the
        # upper right corner is the one that stays when either changes.
        # Nothing until the window has a place.
        self._at: tuple[int, int] | None = None
        self._row_wide = 0
        self._title_shown: str | None = None
        # Whether Mark stands in the row now, as Settings says.
        self._mark_on = False
        # The hint that is to come up when the mouse has rested long enough,
        # and since when the mouse has been off the open menu.
        self._hint_due: Any | None = None
        self._menu_left: float | None = None
        # Where the three dots stand while the menu is open from them: the
        # mouse resting there has not left the menu.
        self._menu_by: tuple[int, int, int, int] | None = None
        # How large the window is while the transcript is open (as it was
        # pulled with the mouse, else what its parts ask for); nothing while
        # it is shut, when it is as large as its row. The least it can be
        # pulled to. And a pull under way: where the mouse took hold, the
        # size and the place then, and which sides it pulls (left or right,
        # up or down: -1, 1, or 0 for neither).
        self._size: tuple[int, int] | None = None
        self._least = (0, 0)
        self._pull: tuple[int, int, int, int, int, int, int, int] | None = None
        # How wide the opened window was pulled with the mouse in this
        # session; nothing while it was not, or was pulled back to its row.
        # Not pulled, it is as wide as its row, in and out: opened while the
        # row still says "Live transcript", it got that row's width and kept
        # it once the row said only "0:06" (the owner, 2026-12-15: it is to
        # come up as narrow as it can be pulled). A width from an earlier
        # session is not taken back (2026-12-28: "as wide as the tools take,
        # no empty room"; see `sized`).
        self._wide_by_hand: int | None = None
        # The buttons' pictures (see `rounded` and `signed`), each made
        # once; and for each button its width, its colours, the sign drawn
        # on it with the sign's colour, its picture and its picture under
        # the mouse, and whether it can be pressed now.
        self._shapes: dict[tuple[Any, ...], Any] = {}
        self._widths: dict[str, int] = {}
        self._fonts: dict[str, Any] = {}
        self._fills: dict[str, tuple[str, str, str]] = {}
        self._signs: dict[str, tuple[str, str, float | None]] = {}
        self._looks: dict[str, list[Any]] = {}
        self._live: dict[str, bool] = {}
        front = window_in_front()
        self._root = root = tk.Tk()
        root.withdraw()
        root.title("Live transcript")
        # No title bar: a short row does not need one, and it would be the
        # largest thing in the window.
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        # A little of what is under it shows through.
        root.attributes("-alpha", LIVE_WINDOW_OPACITY)
        root.configure(bg=_BACKGROUND)
        from tkinter import font as tkfont

        self._font = tkfont.Font(root=root, family="Segoe UI", size=9)
        self._tall = self._font.metrics("linespace") + round(root.winfo_fpixels("5p"))
        self._radius = max(2, round(self._tall * _ROUND_SHARE))
        self._margin = round(root.winfo_fpixels("9p"))
        unit = self._font.measure("0")
        # The window's own edges: thin strips around everything it shows, by
        # which it is pulled larger and smaller while the transcript is open,
        # by each side and each corner as any window is (the owner,
        # 2026-12-07). Each strip has the colour of what it stands beside, and
        # is kept by the sides it pulls: left or right (-1, 1) and up or down.
        self._thin = max(3, round(root.winfo_fpixels("3p")))
        self._edges: dict[tuple[int, int], list[Any]] = {}
        self._edge_row(root, _BACKGROUND, -1).pack(side="top", fill="x")
        self._head = head = tk.Frame(root, bg=_BACKGROUND)
        head.pack(side="top", fill="x")
        self._edge(head, _BACKGROUND, -1, 0).pack(side="left", fill="y")
        self._edge(head, _BACKGROUND, 1, 0).pack(side="right", fill="y")
        inner = tk.Frame(head, bg=_BACKGROUND)
        inner.pack(side="left", fill="both", expand=True)
        # The short row that is always there. Everything in it stands at the
        # right, in one order, and the window grows to the left when the
        # transcript opens: so the button that opens it is in the same place
        # while the window is wide and while it is not (the owner,
        # 2026-12-07: "not that I chase it when it is open and chase it
        # again when it is shut"), and ✕ in the corner does not move either
        # (23:50: "then not even this X at the far right will jump"). Its
        # parts are placed further down, from the right.
        self._bar = top = tk.Frame(inner, bg=_BACKGROUND, padx="4p")
        top.pack(fill="x", pady=("1p", "5p"))
        self._dot = tk.Label(top, text="●", bg=_BACKGROUND, font=("Segoe UI", 11))
        # As wide as a time under an hour, so the row is as wide after ten
        # minutes as after one.
        self._title = tk.Label(
            top,
            bg=_BACKGROUND,
            fg=_TITLE,
            anchor="w",
            font=("Segoe UI", 10, "bold"),
            padx="3p",
            width=_TITLE_CHARACTERS,
        )
        # How loud each side is: two thin bars, one over the other. Always
        # there, so the row keeps its width; empty while nothing is heard.
        self._meter = tk.Canvas(
            top,
            bg=_BACKGROUND,
            highlightthickness=0,
            bd=0,
            width=round(root.winfo_fpixels("24p")),
            height=self._tall,
        )
        # Leaves the window, not the session: for whoever finds it in the way.
        # With a shortcut it is only hidden, and the shortcut brings it back
        # (the hint over it says so).
        self._x = hide = tk.Label(
            top, text="✕", bg=_BACKGROUND, fg=_FAINT, cursor="hand2", padx="4p"
        )
        hide.bind("<Button-1>", lambda _: self._closed())
        # The three dots: the window's menu, for whoever does not think of
        # the right button. Flat as ✕ is, lighter under the mouse. At the
        # row's other end (see where the row is placed, further down).
        self._dots = self._pill(top, round(self._tall * _DOTS_WIDE), self._menu_pressed)
        self._shade(self._dots, _BACKGROUND, _SMALL_HOVER, _BACKGROUND)
        self._enable(self._dots, True, face(BUTTON_MENU), _FAINT)
        self._button = self._pill(
            top, unit * len(BUTTON_CLOSE) + self._margin, self._pressed, bold=True
        )
        # What is the matter, under the row, only while something is.
        self._line = tk.Label(
            inner,
            bg=_BACKGROUND,
            anchor="w",
            justify="left",
            font=("Segoe UI", 9),
            padx="6p",
        )
        self._line_on = False
        # The whole transcript, under the row once its button was pressed,
        # as wide as the row until it is pulled wider: darker than the row.
        # Nothing but the text is in it: the buttons that act on the text
        # are in the row.
        self._more = tk.Frame(root, bg=_TEXT_BACKGROUND)
        # The small buttons. All of them are always drawn, so nothing moves;
        # one that has nothing to do just now cannot be pressed. Mark is in
        # the row only while Settings gives the window one.
        self._small: dict[str, Any] = {}
        self._wide: dict[str, int] = {}
        self._usable: dict[str, bool] = {}
        # What a small button says for a moment after it was pressed
        # ("Copied"), and until when.
        self._done: dict[str, tuple[str, float]] = {}
        for name, width in small_buttons(True).items():
            self._wide[name] = unit * width + self._margin
            self._small[name] = self._pill(
                top, self._wide[name], lambda name=name: self._small_pressed(name)
            )
        # The row, from the right: ✕; the two that are alike and belong
        # together, Stop and Pause; the arrow that opens the transcript;
        # Copy all (and Mark, see `_set_mark`); how loud, for how long, the
        # dot; and last, at the left end, the three dots of the menu. So it
        # reads: ⋮ ● 1:45 ▬ Copy all · ∨ · ⏸ · ■ · ✕.
        # The dots stood between Stop and ✕ until 2026-12-28: a click meant
        # for them that slips lands on the button that ends the session or
        # on the one that takes the window away (the owner: "somehow between
        # stop and x"). Beside the time a slip only takes hold of the window.
        hide.pack(side="right")
        self._button.pack(side="right", padx=(0, "2p"))
        for name in (BUTTON_PAUSE, BUTTON_OPEN, BUTTON_COPY):
            self._small[name].pack(side="right", padx=(0, "4p"))
        self._meter.pack(side="right", padx=("2p", "8p"))
        self._title.pack(side="right")
        self._dot.pack(side="right")
        self._dots.pack(side="right", padx=(0, "2p"))
        self._set_mark(has_mark())
        self._edge_row(self._more, _TEXT_BACKGROUND, 1).pack(side="bottom", fill="x")
        self._edge(self._more, _TEXT_BACKGROUND, -1, 0).pack(side="left", fill="y")
        self._edge(self._more, _TEXT_BACKGROUND, 1, 0).pack(side="right", fill="y")
        # Its text cannot be typed into, and can be selected: the selection
        # is drawn although the window never has the keyboard.
        text_font = tkfont.Font(root=root, family="Segoe UI", size=10)
        self._line_tall = text_font.metrics("linespace") + round(
            root.winfo_fpixels("1p")
        )
        self._text = tk.Text(
            self._more,
            height=LIVE_WINDOW_TEXT_LINES,
            # As wide as the window lets it be (see `_set_open`).
            width=1,
            wrap="word",
            bg=_TEXT_BACKGROUND,
            fg=_TEXT_COLOUR,
            font=text_font,
            relief="flat",
            bd=0,
            highlightthickness=0,
            padx="6p",
            pady="5p",
            spacing1="1p",
            spacing2="1p",
            cursor="xterm",
            insertwidth=0,
            takefocus=0,
            selectbackground=_SELECTION,
            inactiveselectbackground=_SELECTION,
            selectforeground=_TITLE,
            state="disabled",
        )
        # A thin scrollbar with a round thumb, drawn here (`_Scroll`).
        self._scroll = _Scroll(
            tk, self._more, round(root.winfo_fpixels("8p")), self._text.yview
        )
        self._text.configure(yscrollcommand=self._scroll.set)
        # Packed last, the text is what gives way when the window is pulled
        # smaller: the edges and the scrollbar stay.
        self._scroll.widget.pack(side="right", fill="y")
        self._text.pack(side="left", fill="both", expand=True)
        # The mouse wheel over the text: Tk would not say (`watch_the_wheel`).
        # Its turns are counted as they come and acted on at the next look
        # for the shortcut.
        self._wheel = 0
        self._wheel_watch = watch_the_wheel(self._text, self._wheel_turned)
        self._text.tag_configure(STYLE_TIME, foreground=_FAINT)
        self._text.tag_configure(STYLE_TAIL, foreground=_FAINT)
        for who, colour in _WHO_COLOURS.items():
            self._text.tag_configure(who, foreground=colour)
        # A line that is clicked (one of the last sessions): the hand over it.
        self._text.tag_configure(STYLE_LINK, foreground=_TEXT_COLOUR)
        self._text.tag_bind(
            STYLE_LINK, "<Enter>", lambda _: self._text.configure(cursor="hand2")
        )
        self._text.tag_bind(
            STYLE_LINK, "<Leave>", lambda _: self._text.configure(cursor="xterm")
        )
        self._text.tag_bind(_PAST_BACK_TAG, "<Button-1>", lambda _: self._past_chosen())
        # Copy all becomes Copy part as soon as something is selected.
        self._text.bind("<<Selection>>", lambda _: self._draw_small())
        root.update_idletasks()
        # Not bound to the window itself: what is bound there hears of every
        # press in the window. `_gripped` still tells a grip from the rest.
        self._grips = (
            top,
            inner,
            self._dot,
            self._title,
            self._meter,
            self._line,
        )
        for widget in self._grips:
            widget.bind("<ButtonPress-1>", self._gripped)
            widget.bind("<B1-Motion>", self._dragged)
            widget.bind("<ButtonRelease-1>", self._dropped)
        # The menu, at a click with the right button anywhere on the row (and
        # at a click on the three dots), and the hint over the signs that
        # have no words.
        self._menu = _Menu(tk, root, self._font)
        self._hint = _Hint(tk, root, self._font)
        buttons = (hide, self._dots, self._button, *self._small.values())
        for widget in (*self._grips, *buttons):
            widget.bind("<Button-3>", self._menu_asked)
        signs = (
            hide,
            self._dots,
            self._button,
            self._small[BUTTON_PAUSE],
            self._small[BUTTON_OPEN],
        )
        for widget in signs:
            widget.bind("<Enter>", self._hint_soon, add="+")
            widget.bind("<Leave>", lambda _: self._hint_off(), add="+")
            widget.bind("<ButtonPress>", lambda _: self._hint_off(), add="+")
        self._shown = View(TONE_WAITING, "Live transcript", "Starting…")
        if stays:
            self._shown = ready()
        self._draw(self._shown)
        root.update_idletasks()
        size = (root.winfo_reqwidth(), root.winfo_reqheight())
        stored = self._stored()
        kept = from_corner(stored.get(PREFERENCE_CORNER), size[0])
        self._at = placed_at(
            kept or stored.get(PREFERENCE_AT), size, _work_area(root), _desktop(root)
        )
        self._row_wide = size[0]
        root.geometry("+{}+{}".format(*self._at))
        root.deiconify()
        root.update_idletasks()
        self._round()
        leave_the_keyboard(root, front)
        self._follow_settings()
        key = shortcut()
        self._shortcut = Shortcut(key) if key else None
        if self._shortcut and not self._shortcut.start():
            logger.warning(
                "The live window's shortcut %s was not taken by Windows "
                "(another program holds it, or this is not Windows)",
                key.text,
            )
        # Open where it was left open, whatever it then shows: a session's
        # transcript, or the last sessions while none runs (the owner,
        # 2026-12-29: "if it is open, let it always be open; if it is shut,
        # let it stay shut").
        if stored.get(PREFERENCE_OPEN) == live.WINDOW_ON:
            self._set_open(True, keep=False)
        self._tick()
        self._watch()

    @staticmethod
    def _stored() -> dict[str, str]:
        """Return the choices kept in the history database; none when unreadable."""
        try:
            return db.get_preferences()
        except Exception:
            logger.exception("The live window's kept choices could not be read")
            return {}

    def run(self) -> None:
        """Stay on the screen until there is nothing left to show."""
        try:
            self._root.mainloop()
        finally:
            if self._shortcut:
                self._shortcut.stop()
            if self._alive is not None:
                # Its file goes with it: nothing is left to ask back.
                self._alive.close()
                with suppress(OSError):
                    Path(self._alive.name).unlink()

    def _asked_back(self) -> None:
        """Say that this window lives, and come back on the screen when asked.

        The Live tab's "Show the small window" asks (`show`): a window that
        was hidden with ✕ or the shortcut is shown where it was; one that is
        on the screen already stays as it is.
        """
        if self._session is None and not self._stays:
            return
        whose = None if self._stays else self._session
        if self._alive is None:
            # A state folder that cannot be written this instant: at the next look.
            with suppress(OSError):
                self._alive = live.hold_window(whose)
        if live.window_asked(whose) and self._hidden:
            self._show()

    def _round(self) -> None:
        """Round the window's corners; where Windows cannot, give it a square frame."""
        if not round_corners(self._root, _FRAME):
            self._root.configure(
                highlightthickness=1, highlightbackground=_FRAME, highlightcolor=_FRAME
            )

    def _shape(
        self,
        width: int,
        fill: str,
        edge: str,
        drawn: str = "",
        colour: str = "",
        middle: float | None = None,
    ) -> Any:
        """Return a button's picture: a rounded shape, with its sign if it has one."""
        key = (width, fill, edge, drawn, colour, middle)
        if key not in self._shapes:
            rows = rounded(width, self._tall, self._radius, fill, _BACKGROUND, edge)
            if drawn:
                rows = signed(rows, drawn, colour, middle)
            image = self._tk.PhotoImage(
                master=self._root, width=width, height=self._tall
            )
            image.put(" ".join("{" + " ".join(row) + "}" for row in rows))
            self._shapes[key] = image
        return self._shapes[key]

    def _pill(self, parent: Any, width: int, command: Any, bold: bool = False) -> Any:
        """Make a button with rounded corners, in the small buttons' colours.

        Its picture carries the shape and its words lie over it. It is never
        switched off the way Tk does that (Tk then draws a grid over the
        picture): one that cannot be pressed is drawn fainter and does
        nothing (`_live`).

        Args:
            parent: Where it stands.
            width: Its width in pixels.
            command: What a press calls.
            bold: Write its words in bold.

        Returns:
            The button, not placed yet.
        """
        _, text, _ = _SMALL_COLOURS
        font = ("Segoe UI", 9, "bold") if bold else self._font
        button = self._tk.Button(
            parent,
            compound="center",
            relief="flat",
            bd=0,
            highlightthickness=0,
            padx=0,
            pady=0,
            takefocus=0,
            cursor="hand2",
            font=font,
            # Its picture's size, whatever the size of the sign on it.
            width=width,
            height=self._tall,
            bg=_BACKGROUND,
            activebackground=_BACKGROUND,
            fg=text,
            activeforeground=text,
            command=command,
        )
        self._fonts[str(button)] = font
        self._widths[str(button)] = width
        self._live[str(button)] = True
        self._shade(button, _SMALL_COLOURS[0], _SMALL_HOVER, _SMALL_BORDER)
        button.bind("<Enter>", self._over_small)
        button.bind("<Leave>", self._off_small)
        return button

    def _shade(self, button: Any, fill: str, hover: str, edge: str) -> None:
        """Give a button its colours: as it stands, and under the mouse."""
        self._fills[str(button)] = (fill, hover, edge)
        self._dress(button)

    def _dress(self, button: Any) -> None:
        """Make a button's pictures from its colours and its sign, when they changed."""
        key = str(button)
        width = self._widths[key]
        fill, hover, edge = self._fills[key]
        sign_ = self._signs.get(key, ("", "", None))
        look = [
            self._shape(width, fill, edge, *sign_),
            self._shape(width, hover, edge, *sign_),
        ]
        if self._looks.get(key) != look:
            self._looks[key] = look
            button.configure(image=look[0])

    def _enable(self, button: Any, live_: bool, words: str, colour: str) -> None:
        """Write a button's words or draw its sign; say whether it can be pressed.

        Words that end with an arrow ("More ∨") are written without it, and
        the arrow is drawn beside them (`beside`); a sign alone (an arrow
        too) is drawn in the button's middle.
        """
        key = str(button)
        self._live[key] = live_
        name, _, arrow = words.rpartition(" ")
        if name and arrow in _ARROWS:
            spaces, middle = beside(
                self._widths[key],
                self._font.measure(name),
                self._font.measure(" "),
                self._tall,
            )
            self._signs[key] = (arrow, colour, middle)
            words = name + " " * spaces
        elif words in _DRAWN:
            self._signs[key] = (words, colour, None)
            words = ""
        else:
            self._signs[key] = ("", "", None)
        self._dress(button)
        button.configure(
            text=words,
            fg=colour,
            activeforeground=colour,
            cursor="hand2" if live_ else "arrow",
        )

    def _watch(self) -> None:
        """Act on the shortcut and the wheel, which do not come through Tk.

        Hide or show the window when its shortcut was pressed, turn the
        opened text by what the wheel was turned, and ask again soon.
        """
        if self._shortcut and self._shortcut.pressed() % 2:
            if self._hidden:
                self._show()
            else:
                self._hide()
        self._turn_text()
        self._menu_watch()
        self._root.after(LIVE_WINDOW_INPUT_POLL_MS, self._watch)

    def _menu_watch(self) -> None:
        """Close the open menu once the mouse has been off it for a moment.

        The window never has the keyboard, so nothing tells it of a click
        somewhere else, which is what closes any other menu.
        """
        if not self._menu.box:
            return
        x, y = self._root.winfo_pointerxy()
        now = time.monotonic()
        boxes = [box for box in (self._menu.box, self._menu_by) if box]
        if any(b[0] <= x < b[2] and b[1] <= y < b[3] for b in boxes):
            self._menu_left = None
        elif self._menu_left is None:
            self._menu_left = now
        elif now - self._menu_left >= LIVE_WINDOW_MENU_AWAY_SECONDS:
            self._menu.hide()

    def _menu_asked(self, event: Any) -> None:
        """Open the menu where the right button was clicked on the row."""
        self._hint_off()
        self._menu_fill()
        place = popup_at(
            (event.x_root, event.y_root), self._menu.size(), _desktop(self._root)
        )
        self._menu_left = None
        self._menu_by = None
        self._menu.show(*place, self._private is not False)

    def _menu_pressed(self) -> None:
        """Open the menu under the three dots; close it when they are clicked again."""
        self._hint_off()
        if self._menu.box:
            self._menu.hide()
            return
        self._menu_fill()
        dots = self._dots
        left, top = dots.winfo_rootx(), dots.winfo_rooty()
        by = (left, top, left + dots.winfo_width(), top + dots.winfo_height())
        place = popup_under(by, self._menu.size(), _desktop(self._root), self._thin)
        self._menu_left = None
        self._menu_by = by
        self._menu.show(*place, self._private is not False)

    def _menu_fill(self) -> None:
        """Write the menu's lines as things stand now."""
        key = self._shortcut.key.text if self._hides() else ""
        running = self._over_since is None
        lines = menu_lines(
            self._private is not False, self._mark_on, key, running, self._stays
        )
        self._menu.fill(lines, self._menu_chosen)

    def _menu_chosen(self, words: str) -> None:
        """Do what a line of the menu says.

        A switch is kept where Settings keeps it, so the page shows the
        same, and the menu stays to show that it took; the other lines
        close it.
        """
        switches = {
            MENU_PRIVATE: (live.PREFERENCE_WINDOW_PRIVATE, self._private is False),
            MENU_MARK: (live.PREFERENCE_WINDOW_MARK, not self._mark_on),
        }
        try:
            if words in switches:
                key, on = switches[words]
                db.set_preference(key, live.WINDOW_ON if on else live.WINDOW_OFF)
                self._follow_settings()
                self._menu_fill()
                return
            self._menu.hide()
            if words == MENU_RESET:
                self._reset()
            elif words == MENU_CLOSE:
                self._root.destroy()
            else:
                self._closed()
        except Exception:
            logger.exception("The live window's menu could not do: %s", words)

    def _reset(self) -> None:
        """Forget the size and place the window was given; go back to its own."""
        for key in (PREFERENCE_SIZE, PREFERENCE_CORNER, PREFERENCE_AT):
            db.set_preference(key, "")
        self._wide_by_hand = None
        root = self._root
        open_ = self._open
        if open_:
            self._set_open(False, keep=False)
        root.update_idletasks()
        size = (root.winfo_reqwidth(), root.winfo_reqheight())
        self._row_wide = size[0]
        self._put(*placed_at(None, size, _work_area(root), _desktop(root)))
        if open_:
            self._set_open(True, keep=False)

    def _hint_soon(self, event: Any) -> None:
        """Show a hint for what the mouse is on, if it rests there."""
        self._hint_off()
        widget = event.widget
        self._hint_due = self._root.after(
            LIVE_WINDOW_HINT_MS, lambda: self._hint_show(widget)
        )

    def _hint_off(self) -> None:
        """Take the hint away, and the one that was to come."""
        if self._hint_due is not None:
            self._root.after_cancel(self._hint_due)
            self._hint_due = None
        self._hint.hide()

    def _hint_words(self, widget: Any) -> str:
        """Return what there is to say of a part of the row; empty for nothing."""
        running = self._over_since is None
        if widget is self._x:
            key = self._shortcut.key.text if self._hides() else ""
            return close_hint(key, running, self._stays)
        if widget is self._dots:
            return BUTTON_MENU
        if not self._live.get(str(widget)):
            return ""
        if widget is self._button:
            if self._shown.button == BUTTON_START:
                return HINT_START
            # "Close" is written on it; the square is not.
            return "Stop the session" if self._shown.button == BUTTON_STOP else ""
        if widget is self._small[BUTTON_OPEN]:
            if self._idle:
                return HINT_PAST_SHUT if self._open else HINT_PAST
            return BUTTON_SHUT if self._open else BUTTON_OPEN
        resume = BUTTON_RESUME in self._shown.controls
        return BUTTON_RESUME if resume else BUTTON_PAUSE

    def _hint_show(self, widget: Any) -> None:
        """Put the hint under what the mouse rests on (over it at a screen's bottom)."""
        self._hint_due = None
        words = self._hint_words(widget)
        if not words or self._menu.box or self._hidden:
            return
        self._hint.say(words)
        width, height = self._hint.size()
        _, _, right, bottom = _desktop(self._root)
        gap = self._thin
        x = min(widget.winfo_rootx(), right - width)
        y = widget.winfo_rooty() + widget.winfo_height() + gap
        if y + height > bottom:
            y = widget.winfo_rooty() - height - gap
        self._hint.show(x, y, self._private is not False)

    def _hides(self) -> bool:
        """Say whether ✕ only hides the window: a shortcut would show it again."""
        return bool(self._shortcut and self._shortcut.registered)

    def _closed(self) -> None:
        """Take the window away at a click on ✕.

        With a shortcut that Windows took it is hidden, and the shortcut
        shows it again; without one the window's process ends, as before
        there was a shortcut (the session goes on either way). Once the
        session is over there is nothing to come back to: it closes. The
        window that stands with the app always has the next session to come
        back to, so it is hidden whenever the shortcut can show it again.
        """
        running = self._over_since is None
        if (running or self._stays) and self._hides():
            self._hide()
        else:
            self._root.destroy()

    def _hide(self) -> None:
        """Take the window off the screen; it goes on looking at the session."""
        self._hidden = True
        # Whoever hides it has seen how the last session ended.
        self._ended = ""
        self._hint_off()
        self._menu.hide()
        self._root.withdraw()

    def _show(self) -> None:
        """Put the window back on the screen, where it was, without the keyboard."""
        front = window_in_front()
        self._hidden = False
        self._root.deiconify()
        self._root.attributes("-topmost", True)
        self._root.update_idletasks()
        self._round()
        leave_the_keyboard(self._root, front)
        # Told again at the next look: a window that was away is a new one
        # to whoever captures the screen.
        self._private = None
        self._follow_settings()

    def _follow_settings(self) -> None:
        """Do as Settings says now: out of screen captures or in them, Mark or none.

        Asked at every look, so a switch on the page (or in the window's own
        menu) holds for a window that is already there: out of captures off,
        to take a picture of it, and on again.
        """
        private = is_private()
        if private != self._private:
            self._private = private
            if not leave_screen_capture(self._root, private) and private:
                logger.info("The live transcript's window is not hidden from sharing")
            for popup in (self._menu, self._hint):
                if popup.box:
                    leave_screen_capture(popup.widget, private)
        mark = has_mark()
        if mark != self._mark_on:
            self._set_mark(mark)

    def _set_mark(self, on: bool) -> None:
        """Put Mark into the row, left of Copy all, or take it out."""
        self._mark_on = on
        button = self._small[BUTTON_MARK]
        if on:
            button.pack(side="right", padx=(0, "4p"), after=self._small[BUTTON_COPY])
        else:
            button.pack_forget()
        self._refit()

    def _put(self, x: int, y: int) -> None:
        """Move the window's upper left corner (its size as it is, if it has one)."""
        self._at = (x, y)
        if self._size:
            self._root.geometry("{}x{}+{}+{}".format(*self._size, x, y))
        else:
            self._root.geometry(f"+{x}+{y}")

    def _corner(self) -> tuple[int, int]:
        """Return the upper right corner the shut window has, or would have.

        The one that stays where it is whatever the window's width; without
        what the opened window was moved by to stay on the screen.
        """
        left, up = self._moved
        wide = self._size[0] if self._size else self._row_wide
        return self._at[0] + wide + left, self._at[1] + up

    def _refit(self) -> None:
        """Keep the upper right corner in its place when the row's width changed.

        The row is wider with Mark in it, and with a title longer than a
        time ("Ended · 8:32").
        """
        if self._at is None:
            return
        self._root.update_idletasks()
        wide = self._head.winfo_reqwidth()
        if wide == self._row_wide:
            return
        x, y = self._at
        if not self._size:
            self._put(x + self._row_wide - wide, y)
        else:
            # Open, it is as wide as its row, wider or narrower as the row
            # goes; pulled wider than that in this session, as wide as it
            # was pulled.
            self._least = (wide, self._least[1])
            wanted = max(wide, self._wide_by_hand or 0)
            if self._size[0] != wanted:
                x += self._size[0] - wanted
                self._size = (wanted, self._size[1])
                self._put(x, y)
        self._row_wide = wide

    def _tick(self) -> None:
        """Look at the session, and again after a moment."""
        try:
            done = self._look()
        except Exception:
            # A status that cannot be read for a moment, a full disk: the
            # sign that a session runs must not disappear over it.
            logger.exception("The live transcript's window could not look")
            done = False
        if done:
            self._root.destroy()
            return
        self._root.after(self._look_after(), self._tick)

    def _look_after(self) -> int:
        """Return in how many milliseconds the next look is due.

        Sooner while something is waited for: a session being started or
        connecting, the last words after Stop.
        """
        waiting = self._shown.tone == TONE_WAITING or not self._shown.button
        if self._starting is not None or self._asked or waiting:
            return LIVE_WINDOW_QUICK_REFRESH_MS
        return LIVE_WINDOW_REFRESH_MS

    def _look(self) -> bool:
        """Draw the session as it stands.

        Returns:
            True when the window has nothing left to show.
        """
        running = live.is_running()
        status = live.read_status() or {}
        if running and status:
            # What was asked, not what the session has written since: a press
            # on Pause shows at once, not at the status's next second.
            status["paused"] = live.pause_asked()
        now = time.monotonic()
        if self._stays:
            self._look_standing(running, status, now)
            return False
        if live.window_is_up(None):
            # The window that stands with the app has come up, and shows this
            # session too: one window is enough.
            return True
        if self._session is None and running and status.get("pid"):
            self._session = status["pid"]
        mine = belongs(status, self._session)
        if not mine:
            if self._known:
                # Another session has started (it has a window of its own);
                # or the status could not be read this instant: stay.
                return mine is False
            # Not up yet. When it never comes up, whoever started it was
            # told why: the window just leaves.
            return now - self._opened >= LIVE_WINDOW_START_SECONDS
        self._known = True
        self._asked_back()
        shown = self._look_session(status, running)
        if not shown.over:
            return False
        if self._over_since is None:
            self._over_since = now
            self._stay_on_screen()
        return not shown.news and now - self._over_since >= LIVE_WINDOW_END_SECONDS

    def _look_session(self, status: dict[str, Any], running: bool) -> View:
        """Draw the session this window shows, from its status.

        Returns:
            What was drawn.
        """
        self._follow_settings()
        shown = view(status, running)
        if self._asked and not shown.over:
            shown = replace(shown, line="Finishing the last words…", button="")
        self._draw(shown)
        if self._open:
            self._fill(status)
        if shown.news and self._hidden:
            # It ended by itself or failed: that is to be seen.
            self._show()
        return shown

    def _look_standing(self, running: bool, status: dict[str, Any], now: float) -> None:
        """Draw what the window that stands with the app shows now.

        The row with Start while no session runs; a session that has come up,
        whoever started it (this window, the page, a command); and the row
        with Start again once that session is over and its end was seen.

        Args:
            running: Whether a session holds the lock right now.
            status: What the latest session last said about itself.
            now: This moment, on the clock that only goes forward.
        """
        self._asked_back()
        with suppress(queue.Empty):
            problem = self._start_said.get_nowait()
            self._starting = None
            if self._idle:
                self._problem = problem or ""
        writer = status.get("pid")
        if running and writer is not None and (self._idle or writer != self._session):
            self._attach(writer)
        if self._idle:
            self._follow_settings()
            if self._ended and not self._ended_news:
                # How the last session ended is said for a few seconds, for
                # longer while the mouse is on the window (somebody reads it).
                if self._under_mouse():
                    self._ended_since = now
                elif now - self._ended_since >= LIVE_WINDOW_END_SECONDS:
                    self._ended = ""
            self._draw(self._ready())
            if self._open:
                self._fill_past()
            return
        if writer != self._session:
            if writer is not None and not running:
                # Another session came and went between two looks.
                self._go_idle()
            # Else the status could not be read this instant: stay as drawn.
            return
        over = view(status, running)
        if over.over:
            # Start is there at once; how it ended is said under the row.
            self._go_idle(status, over)
            return
        self._look_session(status, running)

    def _ready(self) -> View:
        """Return the row with Start as things stand now (see `ready`)."""
        return ready(
            self._starting is not None,
            self._problem,
            self._open and self._past is not None,
            self._ended,
            self._ended_failed,
        )

    def _under_mouse(self) -> bool:
        """Say whether the mouse is on the window now."""
        root = self._root
        if self._hidden:
            return False
        x, y = root.winfo_pointerxy()
        left, top = root.winfo_rootx(), root.winfo_rooty()
        inside_x = left <= x < left + root.winfo_width()
        return inside_x and top <= y < top + root.winfo_height()

    def _attach(self, session: int) -> None:
        """Turn the standing window to a session that has come up.

        Open or shut, the window stays as it is: where the last sessions
        were open, the session's transcript takes their place.
        """
        self._session = session
        self._idle = False
        self._known = True
        self._over_since = None
        self._asked = False
        self._starting = None
        self._problem = ""
        self._ended = ""
        self._past = None
        self._past_shown = None
        if self._open:
            self._refill()

    def _go_idle(
        self, status: dict[str, Any] | None = None, over: View | None = None
    ) -> None:
        """Go back to the row with Start: the session is over.

        Open or shut, the window stays as it is (the owner, 2026-12-29: "when
        the transcript is open and I stop the session, the transcript folds
        by itself. If it is open, let it always be open"): the transcript of
        the session that was just over stays under the row, to read and to
        copy, with the way to the last sessions above it.

        Args:
            status: What that session last said about itself.
            over: What `view` gives for it; not given, nothing is said of
                how it ended.
        """
        self._idle = True
        self._session = None
        self._over_since = None
        self._asked = False
        self._past = None
        self._past_shown = None
        self._ended = ""
        if status is not None and over is not None:
            self._ended = ended_line(over)
            self._ended_failed = over.tone == TONE_FAILED
            self._ended_news = over.news
            self._ended_since = time.monotonic()
            if self._open and status.get("transcript"):
                self._past = ended_session(status)
                self._past_text = live.read_text(status["transcript"]).rstrip()
            if over.news and self._hidden:
                # It ended by itself or failed: that is to be seen.
                self._show()
        # The row first: the line under it takes room from the text, which
        # is then shown at its end as it stands.
        self._draw(self._ready())
        if self._open:
            self._refill()

    def _start(self) -> None:
        """Start a session, as the Live tab's Start does.

        The start waits until the session is up, which takes seconds, so it
        runs beside the window; what it answers is taken at the next look.
        """
        if self._starting is not None:
            return
        self._starting = time.monotonic()
        self._problem = ""
        self._ended = ""
        threading.Thread(target=self._start_apart, daemon=True).start()
        self._draw(self._ready())

    def _start_apart(self) -> None:
        """Start the session and leave the answer for the window (no Tk here)."""
        try:
            problem = start_session()
        except Exception:
            logger.exception("The live window could not start a session")
            problem = "The live transcript could not be started."
        self._start_said.put(problem)

    def _refill(self) -> None:
        """Write the opened part again: the transcript, or the last sessions."""
        self._text_shown = self._tail_shown = ""
        if self._idle:
            self._fill_past(anew=True)
        else:
            self._fill(live.read_status() or {}, anew=True)

    def _fill_past(self, anew: bool = False) -> None:
        """Show the last sessions under the row, or the one of them that was chosen.

        Args:
            anew: Write everything again (the part was just opened, or
                another line of it was chosen).
        """
        sessions: list[dict[str, Any]] = []
        if self._past is not None:
            drawn: tuple[Any, ...] = ("one", self._past["id"])
        else:
            try:
                sessions = live.past_sessions(LIVE_WINDOW_PAST_SESSIONS)
            except Exception:
                logger.exception("The last sessions could not be read")
            drawn = ("list", *((one["id"], one["title"]) for one in sessions))
        if not anew and drawn == self._past_shown:
            return
        self._past_shown = drawn
        widget = self._text
        widget.configure(state="normal")
        try:
            widget.delete("1.0", "end")
            if self._past is not None:
                widget.insert("end", PAST_BACK, (STYLE_LINK, _PAST_BACK_TAG))
                widget.insert("end", f"\n{past_line(self._past)}\n\n", STYLE_TIME)
                for stretch, style in styled(self._past_text):
                    widget.insert("end", stretch, style or ())
            else:
                widget.insert("end", PAST_HEAD, STYLE_TIME)
                if not sessions:
                    widget.insert("end", f"\n{PAST_NONE}")
                for one in sessions:
                    tag = _PAST_TAG.format(one["id"])
                    widget.tag_bind(
                        tag, "<Button-1>", lambda _, one=one: self._past_chosen(one)
                    )
                    widget.insert("end", "\n")
                    widget.insert("end", past_line(one), (STYLE_LINK, tag))
        finally:
            widget.configure(state="disabled")
        if self._past is not None and self._past.get("from_end"):
            widget.update_idletasks()
            widget.see("end")
        else:
            widget.yview_moveto(0)

    def _past_chosen(self, session: dict[str, Any] | None = None) -> None:
        """Open one of the last sessions under the row, or go back to their list.

        Args:
            session: The one that was clicked; ``None`` for the list.
        """
        if not self._idle:
            return
        text = ""
        if session is not None:
            try:
                text = live.past_text(session["id"]).rstrip()
            except Exception:
                logger.exception("A past session's text could not be read")
        self._past, self._past_text = session, text
        self._fill_past(anew=True)
        # "Copy all" can be pressed while one of them is open.
        self._draw(self._ready())

    def _stay_on_screen(self) -> tuple[int, int]:
        """Move the window left and up when what it shows reached off the screen.

        Returns:
            By how many pixels it was moved left and up; 0 where it fits.
        """
        root = self._root
        if self._at is None:
            return 0, 0
        root.update_idletasks()
        width, height = self._size or (root.winfo_reqwidth(), root.winfo_reqheight())
        _, _, right, bottom = _desktop(root)
        x, y = self._at
        left = max(0, x + width - right)
        up = max(0, y + height - bottom)
        if left or up:
            self._put(x - left, y - up)
        return left, up

    def _set_open(self, open_: bool, keep: bool = True) -> None:
        """Drop the whole transcript down under the short row, or shut it.

        Args:
            open_: Open it.
            keep: Remember the choice for the next session.
        """
        root = self._root
        # The corner that stays: the upper right one, where the buttons are.
        corner = self._corner()
        self._open = open_
        self._edge_cursors(open_)
        self._hint_off()
        root.update_idletasks()
        row = self._head.winfo_reqwidth()
        if open_:
            # As wide as the row (the owner, 2026-12-08 01:54: "when it first
            # comes up, the width equal to the row's"; before, 84 characters
            # of text wide), or as it was pulled in this session; as high as
            # it was pulled the last time, else as its lines ask. Never
            # under the row's width and a few lines of text. All of that is
            # known before the transcript is put in, so the window goes to
            # its size and its place in one step.
            natural = (
                max(row, self._wide_by_hand or 0),
                root.winfo_reqheight() + self._more.winfo_reqheight(),
            )
            spare = LIVE_WINDOW_TEXT_LINES - LIVE_WINDOW_TEXT_LEAST_LINES
            self._least = (row, natural[1] - spare * self._line_tall)
            desktop = _desktop(root)
            self._size = sized(
                self._stored().get(PREFERENCE_SIZE),
                natural,
                self._least,
                (desktop[2] - desktop[0], desktop[3] - desktop[1]),
            )
            # It grows to the left and down; where that would reach off the
            # screens it is moved, and moved back when it is shut.
            at, self._moved = opened_at(corner, self._size, desktop)
            self._put(*at)
            self._more.pack(fill="both", expand=True)
            self._refill()
            self._draw_line(self._shown)
            root.update_idletasks()
            # A transcript is read from its end, the last sessions from the top.
            from_end = not self._idle or (self._past or {}).get("from_end")
            self._text.see("end" if from_end else "1.0")
        else:
            # As large as its row again, in one step as well.
            tall = root.winfo_reqheight() - self._more.winfo_reqheight()
            self._more.pack_forget()
            self._size = None
            self._moved = (0, 0)
            self._row_wide = row
            self._at = (corner[0] - row, corner[1])
            root.geometry("{}x{}+{}+{}".format(row, tall, *self._at))
            root.update_idletasks()
            root.geometry("")
            self._draw_line(self._shown)
        self._draw_small()
        if keep:
            try:
                db.set_preference(
                    PREFERENCE_OPEN, live.WINDOW_ON if open_ else live.WINDOW_OFF
                )
            except Exception:
                logger.exception("Whether the transcript is open could not be kept")

    def _fill(self, status: dict[str, Any], anew: bool = False) -> None:
        """Bring the opened transcript up to what its file and the session say.

        Only what is new is added, so a selection and the place the text was
        scrolled to stay; the newest words are followed for as long as the
        text stands at its end. The words of a turn that is not final yet
        come last, in a fainter colour, and are replaced as they change.

        Args:
            status: What the session last said about itself.
            anew: Write everything again (the part was just opened).
        """
        text = live.read_text(status.get("transcript")).rstrip("\n")
        tail = " ".join(str(status.get("tail") or "").split())
        if not anew and (text, tail) == (self._text_shown, self._tail_shown):
            return
        widget = self._text
        follow = widget.yview()[1] >= 1.0
        more = None if anew else grown(self._text_shown, text)
        widget.configure(state="normal")
        try:
            unfinished = widget.tag_ranges(STYLE_TAIL)
            if unfinished:
                widget.delete(unfinished[0], unfinished[-1])
            if more is None:
                widget.delete("1.0", "end")
                more = text
            for stretch, style in styled(more):
                widget.insert("end", stretch, style or ())
            if tail:
                widget.insert("end", f"\n\n{tail}" if text else tail, STYLE_TAIL)
        finally:
            widget.configure(state="disabled")
        self._text_shown, self._tail_shown = text, tail
        if follow or anew:
            widget.see("end")

    def _wheel_turned(self, delta: int) -> None:
        """Note a turn of the wheel over the text (no Tk here: see the caller)."""
        self._wheel += delta

    def _turn_text(self) -> None:
        """Move the opened transcript by what the wheel was turned since last asked."""
        lines = int(self._wheel * _WHEEL_LINES / _WHEEL_NOTCH)
        if not lines:
            return
        # What is less than a line (a wheel with fine steps) is kept.
        self._wheel -= lines * _WHEEL_NOTCH // _WHEEL_LINES
        if self._open:
            self._text.yview_scroll(-lines, "units")

    def _selected(self) -> str:
        """Return what is selected in the opened transcript; empty for nothing."""
        if not self._open:
            return ""
        try:
            return self._text.get("sel.first", "sel.last")
        except self._tk.TclError:
            return ""

    def _draw(self, shown: View) -> None:
        """Put a view into the widgets."""
        self._shown = shown
        self._beat += 1
        self._dot.configure(fg=_DOT[shown.tone][self._beat % 2])
        words = brief(shown)
        if words != self._title_shown:
            self._title_shown = words
            self._title.configure(text=words, width=max(_TITLE_CHARACTERS, len(words)))
            self._refit()
        self._draw_line(shown)
        # Stop is red while it can stop; grey as Close, and while a stop
        # that was asked for is on its way (its sign then fainter). Start,
        # in its place while no session runs, is green; grey and fainter
        # while a start is on its way.
        start = self._idle
        fill, hover, sign = _START_COLOURS if start else _STOP_COLOURS
        if shown.over or not shown.button:
            fill, hover, sign = _CLOSE_COLOURS
        live_ = bool(shown.button)
        self._shade(self._button, fill, hover, fill)
        self._enable(
            self._button,
            live_,
            face(shown.button or (BUTTON_START if start else BUTTON_STOP)),
            sign if live_ else _SMALL_COLOURS[2],
        )
        self._draw_levels(shown.levels)
        self._draw_small()

    def _draw_line(self, shown: View) -> None:
        """Show the line under the row while it has something to say, else no line."""
        if not shows_line(shown):
            if self._line_on:
                self._line.pack_forget()
                self._line_on = False
            return
        # As wide as the window is: the row's width, or what it was pulled to.
        width = self._size[0] if self._size else self._head.winfo_reqwidth()
        self._line.configure(
            text=shown.line,
            fg=_LINE[shown.tone],
            wraplength=max(1, width - 2 * self._margin),
        )
        if not self._line_on:
            self._line.pack(fill="x", after=self._bar, pady=(0, "5p"))
            self._line_on = True
            if not self._open:
                # Grown by a line at the bottom of the screen.
                self._stay_on_screen()

    def _draw_small(self) -> None:
        """Say on each small button what it does now, and whether it can be pressed."""
        controls = self._shown.controls
        now = time.monotonic()
        _, text, faint = _SMALL_COLOURS
        for name, button in self._small.items():
            # Three places are shared: Pause with Resume, Copy all with Copy
            # part (while something is selected), the arrow that opens the
            # transcript with the one that shuts it.
            label = name
            usable = name in controls
            if name == BUTTON_PAUSE and BUTTON_RESUME in controls:
                label, usable = BUTTON_RESUME, True
            elif name == BUTTON_COPY and self._selected():
                label = BUTTON_COPY_PART
            elif name == BUTTON_OPEN and self._open:
                label = BUTTON_SHUT
            said, until = self._done.get(name, ("", 0.0))
            words = said if now < until else face(label)
            fits = self._font.measure(words) <= self._wide[name] - self._radius
            if words not in _DRAWN and not fits:
                words = _FACE_FAILED
            self._usable[name] = usable
            self._enable(button, usable, words, text if usable else faint)

    def _draw_levels(self, levels: tuple[tuple[str, float, bool], ...]) -> None:
        """Draw a thin bar a side, one over the other, in each side's colour."""
        canvas = self._meter
        canvas.delete("all")
        if not levels:
            return
        width, height = int(canvas.cget("width")), int(canvas.cget("height"))
        track, quiet = _LEVEL_COLOURS
        thick = max(3, height // 6)
        gap = max(2, thick // 2)
        top = (height - len(levels) * thick - (len(levels) - 1) * gap) / 2
        for index, (label, share, loud) in enumerate(levels):
            upper = top + index * (thick + gap)
            canvas.create_rectangle(0, upper, width, upper + thick, fill=track, width=0)
            if share > 0:
                canvas.create_rectangle(
                    0,
                    upper,
                    width * share,
                    upper + thick,
                    fill=_LEVEL_SHADES[label] if loud else quiet,
                    width=0,
                )

    def _pressed(self) -> None:
        """Stop the session, or close the window once it is over."""
        if not self._live[str(self._button)]:
            return
        if self._idle:
            self._start()
            return
        if self._over_since is not None or not live.request_stop():
            # Over: nothing is left to show. The window that stands with the
            # app goes back to its row with Start.
            if self._stays:
                self._go_idle()
            else:
                self._root.destroy()
            return
        self._asked = True
        shown = view(live.read_status(), running=True)
        self._draw(replace(shown, line="Finishing the last words…", button=""))

    def _small_pressed(self, name: str) -> None:
        """Do what a small button says, and show that it was done."""
        if not self._usable.get(name):
            return
        try:
            said = self._do(name)
        except Exception:
            # A clipboard another program holds, a state folder that cannot
            # be written this instant: the window stays, and says so.
            logger.exception("The live window's %s did not work", name)
            said = "Not done"
        if said:
            self._done[name] = (said, time.monotonic() + LIVE_WINDOW_DONE_SECONDS)
        with suppress(Exception):
            self._look()

    def _do(self, name: str) -> str:
        """Pause or resume, mark this moment, copy, or open the whole transcript.

        Returns:
            What the button says for a moment afterwards; empty when what
            changed shows by itself (Pause becomes Resume, the text opens).
        """
        if name == BUTTON_MARK:
            return "Marked" if live.request_mark() else ""
        if name == BUTTON_OPEN:
            # Open or shut is one choice, kept: the window comes up as it
            # was left, whether a session runs or not.
            self._set_open(not self._open)
            if self._idle and not self._open:
                self._past = None
            return ""
        if name == BUTTON_COPY:
            # What is selected in the opened text, else all of the file (of
            # the one of the last sessions that is open, while none runs).
            text = self._selected()
            if not text and self._idle:
                text = self._past_text
            elif not text:
                status = live.read_status() or {}
                text = live.read_text(status.get("transcript")).rstrip()
            if not text:
                return "Nothing yet"
            return "Copied" if to_clipboard(self._root, text) else "Not copied"
        if live.pause_asked():
            live.request_resume()
        else:
            live.request_pause()
        return ""

    def _over_small(self, event: Any) -> None:
        """Lighten a button under the mouse, when it can be pressed."""
        key = str(event.widget)
        if self._live.get(key):
            event.widget.configure(image=self._looks[key][1])

    def _off_small(self, event: Any) -> None:
        """Give a button its own colour back when the mouse leaves it."""
        event.widget.configure(image=self._looks[str(event.widget)][0])

    def _gripped(self, event: Any) -> None:
        """Note where in the window the mouse took hold of it, if on a grip.

        A press on the opened text, its scrollbar, an edge or a button is
        theirs: a drag there selects text, moves the scrollbar or pulls the
        window larger, and does not move it.
        """
        self._held = any(event.widget is grip for grip in self._grips)
        self._menu.hide()
        if self._held:
            # Where Windows has it now: that is where the mouse took it.
            self._at = (self._root.winfo_x(), self._root.winfo_y())
        self._grip = (event.x_root - self._at[0], event.y_root - self._at[1])

    def _dragged(self, event: Any) -> None:
        """Move the window with the mouse that holds it by a grip."""
        if not self._held:
            return
        self._put(event.x_root - self._grip[0], event.y_root - self._grip[1])
        # Where it is put by hand is where it stays when the text is shut.
        self._moved = (0, 0)

    def _dropped(self, _: Any) -> None:
        """Keep the place the window was left at for the next session.

        What is kept is its upper right corner, as the shut window has it:
        moved only to keep the opened transcript on the screen, it is the
        place it came from.
        """
        if not self._held:
            return
        self._held = False
        self._keep_corner()

    def _keep_corner(self) -> None:
        """Keep the window's upper right corner for the next session."""
        try:
            db.set_preference(PREFERENCE_CORNER, "{},{}".format(*self._corner()))
        except Exception:
            logger.exception("The window's place could not be kept")

    def _edge(self, parent: Any, colour: str, sideways: int, down: int) -> Any:
        """Make one strip of the window's edge.

        Args:
            parent: Where it stands.
            colour: The colour of what it stands beside.
            sideways: Which side it pulls: -1 the left, 1 the right, 0 neither.
            down: -1 the upper side, 1 the lower, 0 neither. A strip that
                pulls two sides is a corner.

        Returns:
            The strip, not placed yet.
        """
        corner = bool(sideways and down)
        strip = self._tk.Frame(
            parent,
            bg=colour,
            width=round(self._root.winfo_fpixels("9p")) if corner else self._thin,
            height=self._thin,
        )
        strip.bind(
            "<ButtonPress-1>", lambda event: self._pull_begun(event, sideways, down)
        )
        strip.bind("<B1-Motion>", self._pulled)
        strip.bind("<ButtonRelease-1>", self._pull_done)
        self._edges.setdefault((sideways, down), []).append(strip)
        return strip

    def _edge_row(self, parent: Any, colour: str, down: int) -> Any:
        """Make the window's upper or lower edge: a strip with a corner at each end."""
        row = self._tk.Frame(parent, bg=colour)
        self._edge(row, colour, -1, down).pack(side="left")
        self._edge(row, colour, 1, down).pack(side="right")
        self._edge(row, colour, 0, down).pack(side="left", fill="x", expand=True)
        return row

    def _edge_cursors(self, pulling: bool) -> None:
        """Show over each edge which way it pulls, while the window can be pulled."""
        for sides, strips in self._edges.items():
            for strip in strips:
                strip.configure(cursor=_EDGE_CURSORS[sides] if pulling else "")

    def _pull_begun(self, event: Any, sideways: int, down: int) -> None:
        """Note where the mouse took hold of an edge of the opened window."""
        self._menu.hide()
        if self._size:
            self._pull = (
                event.x_root,
                event.y_root,
                *self._size,
                *self._at,
                sideways,
                down,
            )

    def _pulled(self, event: Any) -> None:
        """Make the opened window larger or smaller with the mouse on its edge.

        The sides that are not pulled stay where they are; the window gets
        no smaller than its row and a few lines of text, and no side leaves
        the screen.
        """
        if not self._pull:
            return
        x, y, width, height, left, top, sideways, down = self._pull
        root = self._root
        west, north, east, south = _desktop(root)
        most = (
            left + width - west if sideways < 0 else east - left,
            top + height - north if down < 0 else south - top,
        )
        self._size = fitted(
            (
                width + sideways * (event.x_root - x),
                height + down * (event.y_root - y),
            ),
            self._least,
            most,
        )
        self._put(
            left + width - self._size[0] if sideways < 0 else left,
            top + height - self._size[1] if down < 0 else top,
        )

    def _pull_done(self, _: Any) -> None:
        """Keep the size the window was pulled to, and where its corner is now."""
        if not self._pull or not self._size:
            return
        sideways, down = self._pull[6:]
        self._pull = None
        if sideways:
            # Wider than its row, it stays that wide for this session;
            # pulled back to the row's width, it follows the row again.
            wide = self._size[0]
            self._wide_by_hand = wide if wide > self._least[0] else None
        # The right side or the upper one, put somewhere by hand, is where
        # the shut window's corner is from now on.
        left, up = self._moved
        self._moved = (0 if sideways > 0 else left, 0 if down < 0 else up)
        self._draw_line(self._shown)
        try:
            db.set_preference(PREFERENCE_SIZE, "{},{}".format(*self._size))
        except Exception:
            logger.exception("The window's size could not be kept")
        self._keep_corner()


def main(argv: list[str] | None = None) -> int:
    """Show the window until its session is over and that has been seen.

    Args:
        argv: The session's process id, if the window is for one session;
            ``--stay`` for the window that stands with the app, which stays
            until it is closed (default: the process's own arguments).

    Returns:
        The exit code: 0, also when there is no screen to show a window on.
    """
    arguments = sys.argv[1:] if argv is None else argv
    stays = "--stay" in arguments
    session = int(arguments[0]) if arguments and arguments[0].isdigit() else None
    if stays:
        session = None
    enable_file_log()
    alive = None
    if session is not None or stays:
        # Before anything is built: a window takes a few seconds to come up,
        # and a second press on "Show the small window" in that time starts a
        # second process. It leaves here, and the first is asked to show.
        with suppress(OSError):
            alive = live.hold_window(session)
            if alive is None:
                live.request_window(session)
                return 0
    try:
        import tkinter as tk
    except ImportError:
        logger.warning("No tkinter in this Python: the live window is not shown")
        return 0
    _sharp_text()
    try:
        _Window(tk, session, alive, stays).run()
    except tk.TclError as exc:
        # No display (a server, a session without a desktop).
        logger.warning("The live transcript's window could not be shown: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
