"""The small window that says a live transcript is running, with its Stop button.

A meeting's transcript runs in a process nobody sees (:mod:`live`): started
from the page it outlives the browser tab, started by an agent it has no page
at all. This window is the sign that this computer is listening: a dot, for
how long, the newest words, how loud each side is, and Stop. Under them is
what one reaches for in
the middle of a call without going to the page: Pause and Resume, a mark for
this moment (when Settings gives it one), a copy of the whole transcript, and
"Transcript ▼", which opens the whole transcript under them, in a wider
window: who said what and when, to read back, select and copy without going
to the browser. It stays on
top of the other windows, is left out of screenshots and screen sharing where
Windows can do that (unless Settings says otherwise), has a thin frame so
that it is found on a dark background, can be dragged to wherever it is not
in the way (it comes back there the next time), and is hidden and shown
again with a shortcut that works from any program (:mod:`hotkey`).

It is a process of its own, started by the session's process (``cli.py
live``) and tied to it only through the session's state folder: it reads the
status (:func:`live.read_status`) and asks for a stop, a pause or a mark the
way any other process does (:func:`live.request_stop`). So a fault in a window
cannot end a meeting's transcript. What it shows is decided by :func:`view`,
which knows nothing of windows and is what the tests look at.
"""

import os
import queue
import re
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, replace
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
    LIVE_WINDOW_INPUT_POLL_MS,
    LIVE_WINDOW_MARGIN,
    LIVE_WINDOW_REFRESH_MS,
    LIVE_WINDOW_START_SECONDS,
    LIVE_WINDOW_TEXT_CHARACTERS,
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

BUTTON_STOP = "Stop"
BUTTON_CLOSE = "Close"
# The small buttons under the text. Pause and Resume share a place.
BUTTON_PAUSE = "Pause"
BUTTON_RESUME = "Resume"
BUTTON_MARK = "Mark"
BUTTON_COPY = "Copy all"
# What Copy all says while some of the opened transcript is selected: it
# copies that part.
BUTTON_COPY_PART = "Copy part"
# The button that opens the whole transcript under the window's lines, and
# what it says while that is open: one name with an arrow that turns, as on
# anything that drops down ("Show all" and "Show less" did not look like the
# same button; the owner, 2026-12-07).
BUTTON_OPEN = "Transcript ▼"
BUTTON_SHUT = "Transcript ▲"

# Where the window was dragged to, kept with the other choices in the history
# database: "x,y" of its top left corner. And whether the whole transcript was
# open in it when it was last used.
PREFERENCE_AT = "live_window_at"
PREFERENCE_OPEN = "live_window_open"

_BACKGROUND = "#1e2227"
_TITLE = "#f2f4f7"
_FAINT = "#8b949e"
# A thin line around the window: on a dark background it would drown without
# one (the owner, 2026-12-07).
_FRAME = "#6b7480"
# The opened transcript: its background, a selection in it, and the colour of
# each side's label (the keys of :data:`config.LIVE_WHO_LABELS`).
_TEXT_BACKGROUND = "#0d1014"
_TEXT_COLOUR = "#e6e9ee"
_TEXT_BORDER = "#4a525d"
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
}
_LINE = {
    TONE_WAITING: "#b8c0cc",
    TONE_LISTENING: "#b8c0cc",
    TONE_WARNING: "#f5c56b",
    TONE_PAUSED: "#f5c56b",
    TONE_ENDED: "#b8c0cc",
    TONE_FAILED: "#ff9b9b",
}
_STOP_COLOURS = ("#d1373a", "#ffffff")
_CLOSE_COLOURS = ("#3a414a", "#f2f4f7")
# The small buttons: their background, their text, and the text of one that
# cannot be pressed just now; then the line around each and its background
# under the mouse. Lighter than the window and with a line of their own: in
# one shade of grey nobody saw where a button ends (the owner, 2026-12-07).
_SMALL_COLOURS = ("#39414b", "#f2f4f7", "#7d8590")
_SMALL_BORDER = "#5c6570"
_SMALL_HOVER = "#4a5461"
# The scrollbar of the opened transcript.
_SCROLL = "#5c6570"
# The bars that show how loud each side is: what each is called (as the
# transcript names the sides), and the colours of an empty bar, of sound too
# quiet to count as speech, and of speech.
_LEVEL_LABELS = {
    live.SIDE_SPEAKERS: "Them",
    live.SIDE_MICROPHONE: "Me",
    live.SIDE_RECORDING: "Sound",
}
_LEVEL_COLOURS = ("#39414b", "#7d8590", "#3fb950")
_LEVEL_FONT = ("Segoe UI", 8)
_LINE_CHARACTERS = 46
_LINES = 2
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


def small_buttons(mark: bool) -> dict[str, int]:
    """Return the small buttons the window draws, with how wide each is.

    Wide enough for whatever each one says ("Resume", "Nothing yet"), so the
    others do not move when its words change.

    Args:
        mark: Whether Settings gives the window a Mark button.

    Returns:
        Each button's label (Pause stands for Resume too, Copy all for Copy
        part, the opening arrow for the shutting one) and its width in
        characters, in the order they stand. The last one opens the
        transcript and stands apart, at the right.
    """
    widths = {BUTTON_PAUSE: 7, BUTTON_MARK: 7, BUTTON_COPY: 10, BUTTON_OPEN: 12}
    if not mark:
        del widths[BUTTON_MARK]
    return widths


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


def start() -> bool:
    """Open the window for the session this process is about to run.

    Returns:
        False when the window's process could not be started; the session
        goes on without it.
    """
    command = [sys.executable, str(BASE_DIR / "live_window.py"), str(os.getpid())]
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


class _Window:
    """The window on the screen: two lines, a button, and a look every second."""

    def __init__(self, tk: Any, session: int | None) -> None:
        """Build the window and take the first look.

        Args:
            tk: The ``tkinter`` module.
            session: The process id of the session this window is for;
                ``None`` for whichever session is running.
        """
        self._tk = tk
        self._session = session
        self._opened = time.monotonic()
        self._known = False
        self._over_since: float | None = None
        self._asked = False
        self._beat = 0
        self._grip = (0, 0)
        # The parts the window is dragged by, and whether the mouse went down
        # on one of them: what is bound to the window is told of every press
        # in it, and a drag over the opened text selects, it does not move.
        self._grips: tuple[Any, ...] = ()
        self._held = False
        # Taken off the screen with the shortcut or ✕ (the session goes on,
        # and so does this process, to be shown again).
        self._hidden = False
        # Whether Windows was last told to leave the window out of captures.
        self._private: bool | None = None
        # The whole transcript under the window's lines: whether it is open,
        # what of the file and of the unfinished words is in it, and by how
        # much the window was moved up to keep it on the screen.
        self._open = False
        self._text_shown = ""
        self._tail_shown = ""
        self._moved = (0, 0)
        self._wrap = 0
        front = window_in_front()
        self._root = root = tk.Tk()
        root.withdraw()
        root.title("Live transcript")
        # No title bar: two lines of text do not need one, and it would be
        # the largest thing in the window.
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(
            bg=_BACKGROUND,
            padx="8p",
            pady="6p",
            highlightthickness=1,
            highlightbackground=_FRAME,
            highlightcolor=_FRAME,
        )
        top = tk.Frame(root, bg=_BACKGROUND)
        top.pack(fill="x")
        self._dot = tk.Label(top, text="●", bg=_BACKGROUND, font=("Segoe UI", 11))
        self._dot.pack(side="left")
        self._title = tk.Label(
            top,
            bg=_BACKGROUND,
            fg=_TITLE,
            anchor="w",
            font=("Segoe UI", 10, "bold"),
            padx="4p",
        )
        self._title.pack(side="left", fill="x", expand=True)
        # Leaves the window, not the session: for whoever finds it in the way.
        # With a shortcut it is only hidden, and the shortcut brings it back.
        hide = tk.Label(
            top, text="✕", bg=_BACKGROUND, fg=_FAINT, cursor="hand2", padx="4p"
        )
        hide.pack(side="right")
        hide.bind("<Button-1>", lambda _: self._closed())
        self._button = tk.Button(
            top,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
            padx="8p",
            pady="1p",
            command=self._pressed,
        )
        self._button.pack(side="right")
        self._line = tk.Label(
            root,
            bg=_BACKGROUND,
            anchor="nw",
            justify="left",
            font=("Segoe UI", 9),
            width=_LINE_CHARACTERS,
            height=_LINES,
        )
        self._line.pack(fill="x", pady=("3p", 0))
        # How loud each side is. Always there, so the window keeps its size;
        # empty while the session does not listen. As high as its labels.
        self._meter = tk.Canvas(root, bg=_BACKGROUND, highlightthickness=0, bd=0)
        probe = self._meter.create_text(
            0, 0, text="Them", anchor="nw", font=_LEVEL_FONT
        )
        box = self._meter.bbox(probe)
        self._meter.delete(probe)
        self._meter.configure(height=box[3] - box[1], width=1)
        self._meter.pack(fill="x", pady=("3p", 0))
        # The small buttons. All of them are always drawn, so the window keeps
        # its size; one that has nothing to do just now cannot be pressed.
        # Mark only when Settings gives it one, as it stood at the start.
        row = tk.Frame(root, bg=_BACKGROUND)
        row.pack(fill="x", pady=("4p", 0))
        background, text, faint = _SMALL_COLOURS
        self._small: dict[str, Any] = {}
        # What a small button says for a moment after it was pressed
        # ("Copied"), and until when.
        self._done: dict[str, tuple[str, float]] = {}
        for name, width in small_buttons(has_mark()).items():
            # A line around each, as a frame one pixel larger than the button.
            edge = tk.Frame(row, bg=_SMALL_BORDER, padx=1, pady=1)
            button = tk.Button(
                edge,
                text=name,
                width=width,
                relief="flat",
                bd=0,
                cursor="hand2",
                takefocus=0,
                font=("Segoe UI", 8),
                padx="6p",
                pady="1p",
                bg=background,
                fg=text,
                activebackground=_SMALL_HOVER,
                activeforeground=text,
                disabledforeground=faint,
                command=lambda name=name: self._small_pressed(name),
            )
            button.pack()
            button.bind("<Enter>", self._over_small)
            button.bind("<Leave>", self._off_small)
            # The one that opens the transcript stands apart, at the right.
            if name == BUTTON_OPEN:
                edge.pack(side="right")
            else:
                edge.pack(side="left", padx=(0, "4p"))
            self._small[name] = button
        # The whole transcript, under everything else once its button was
        # pressed, wider than the window was (the window grows with it). Its
        # text cannot be typed into, and can be selected: the selection is
        # drawn although the window never has the keyboard. Darker than the
        # window, with a line around it and the pointer of a text.
        self._more = tk.Frame(root, bg=_TEXT_BORDER, padx=1, pady=1)
        self._text = tk.Text(
            self._more,
            height=LIVE_WINDOW_TEXT_LINES,
            width=LIVE_WINDOW_TEXT_CHARACTERS,
            wrap="word",
            bg=_TEXT_BACKGROUND,
            fg=_TEXT_COLOUR,
            font=("Segoe UI", 10),
            relief="flat",
            bd=0,
            highlightthickness=0,
            padx="6p",
            pady="4p",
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
        # A scrollbar in the window's colours (Windows' own is white).
        from tkinter import ttk

        style = ttk.Style(root)
        style.theme_use("clam")
        groove = _SCROLL
        style.configure(
            "Live.Vertical.TScrollbar",
            background=groove,
            troughcolor=_TEXT_BACKGROUND,
            bordercolor=_TEXT_BACKGROUND,
            lightcolor=groove,
            darkcolor=groove,
            arrowcolor=_FAINT,
            gripcount=0,
        )
        style.map("Live.Vertical.TScrollbar", background=[("active", _FRAME)])
        scroll = ttk.Scrollbar(
            self._more,
            orient="vertical",
            command=self._text.yview,
            style="Live.Vertical.TScrollbar",
        )
        self._text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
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
        # Copy all becomes Copy part as soon as something is selected.
        self._text.bind("<<Selection>>", lambda _: self._draw_small())
        root.update_idletasks()
        # Longer text goes on to the next line instead of being cut off.
        self._wrap = self._line.winfo_reqwidth()
        self._line.configure(wraplength=self._wrap)
        # Bound to the window itself too (its margins are a grip), and what is
        # bound there hears of every press in the window: `_gripped` tells
        # the grips from the text and the buttons.
        self._grips = (root, top, row, self._dot, self._title, self._line, self._meter)
        for widget in self._grips:
            widget.bind("<ButtonPress-1>", self._gripped)
            widget.bind("<B1-Motion>", self._dragged)
            widget.bind("<ButtonRelease-1>", self._dropped)
        self._shown = View(TONE_WAITING, "Live transcript", "Starting…")
        self._draw(self._shown)
        root.update_idletasks()
        size = (root.winfo_reqwidth(), root.winfo_reqheight())
        stored = self._stored()
        x, y = placed_at(
            stored.get(PREFERENCE_AT), size, _work_area(root), _desktop(root)
        )
        root.geometry(f"+{x}+{y}")
        root.deiconify()
        root.update_idletasks()
        leave_the_keyboard(root, front)
        self._keep_private()
        key = shortcut()
        self._shortcut = Shortcut(key) if key else None
        if self._shortcut and not self._shortcut.start():
            logger.warning(
                "The live window's shortcut %s was not taken by Windows "
                "(another program holds it, or this is not Windows)",
                key.text,
            )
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
        self._root.after(LIVE_WINDOW_INPUT_POLL_MS, self._watch)

    def _closed(self) -> None:
        """Take the window away at a click on ✕.

        With a shortcut that Windows took it is hidden, and the shortcut
        shows it again; without one the window's process ends, as before
        there was a shortcut (the session goes on either way). Once the
        session is over there is nothing to come back to: it closes.
        """
        running = self._over_since is None
        if running and self._shortcut and self._shortcut.registered:
            self._hide()
        else:
            self._root.destroy()

    def _hide(self) -> None:
        """Take the window off the screen; it goes on looking at the session."""
        self._hidden = True
        self._root.withdraw()

    def _show(self) -> None:
        """Put the window back on the screen, where it was, without the keyboard."""
        front = window_in_front()
        self._hidden = False
        self._root.deiconify()
        self._root.attributes("-topmost", True)
        self._root.update_idletasks()
        leave_the_keyboard(self._root, front)
        # Told again at the next look: a window that was away is a new one
        # to whoever captures the screen.
        self._private = None
        self._keep_private()

    def _keep_private(self) -> None:
        """Leave the window out of screen captures, or let it in, as Settings says.

        Asked at every look, so the switch on the page holds for a window
        that is already there: off, to take a picture of it, and on again.
        """
        private = is_private()
        if private == self._private:
            return
        self._private = private
        if not leave_screen_capture(self._root, private) and private:
            logger.info("The live transcript's window is not hidden from sharing")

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
        self._root.after(LIVE_WINDOW_REFRESH_MS, self._tick)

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
        if self._session is None and running and status.get("pid"):
            self._session = status["pid"]
        mine = belongs(status, self._session)
        now = time.monotonic()
        if not mine:
            if self._known:
                # Another session has started (it has a window of its own);
                # or the status could not be read this instant: stay.
                return mine is False
            # Not up yet. When it never comes up, whoever started it was
            # told why: the window just leaves.
            return now - self._opened >= LIVE_WINDOW_START_SECONDS
        self._known = True
        self._keep_private()
        shown = view(status, running)
        if self._asked and not shown.over:
            shown = replace(shown, line="Finishing the last words…", button="")
        self._draw(shown)
        if self._open:
            self._fill(status)
        if shown.news and self._hidden:
            # It ended by itself or failed: that is to be seen.
            self._show()
        if not shown.over:
            return False
        if self._over_since is None:
            self._over_since = now
            self._stay_on_screen()
        return not shown.news and now - self._over_since >= LIVE_WINDOW_END_SECONDS

    def _stay_on_screen(self) -> tuple[int, int]:
        """Move the window left and up when what it shows reached off the screen.

        Returns:
            By how many pixels it was moved left and up; 0 where it fits.
        """
        root = self._root
        root.update_idletasks()
        _, _, right, bottom = _desktop(root)
        left = max(0, root.winfo_x() + root.winfo_reqwidth() - right)
        up = max(0, root.winfo_y() + root.winfo_reqheight() - bottom)
        if left or up:
            root.geometry(f"+{root.winfo_x() - left}+{root.winfo_y() - up}")
        return left, up

    def _set_open(self, open_: bool, keep: bool = True) -> None:
        """Open the whole transcript under the window's lines, or shut it.

        Args:
            open_: Open it.
            keep: Remember the choice for the next session.
        """
        root = self._root
        self._open = open_
        if open_:
            self._more.pack(fill="both", expand=True, pady=("4p", 0))
            self._text_shown = self._tail_shown = ""
            self._fill(live.read_status() or {}, anew=True)
            self._text.see("end")
            # Opened at the right or the bottom of the screen it would reach
            # off it.
            self._moved = self._stay_on_screen()
            # The newest words use the width the window now has.
            self._line.configure(wraplength=max(self._wrap, self._line.winfo_width()))
        else:
            self._more.pack_forget()
            self._line.configure(wraplength=self._wrap)
            root.update_idletasks()
            left, up = self._moved
            if left or up:
                root.geometry(f"+{root.winfo_x() + left}+{root.winfo_y() + up}")
                self._moved = (0, 0)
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
        self._title.configure(text=shown.title)
        # Two lines while it listens, so the window does not change its size
        # with every word; as many as it takes for how a session ended.
        self._line.configure(
            text=shown.line, fg=_LINE[shown.tone], height=0 if shown.over else _LINES
        )
        background, text = _CLOSE_COLOURS if shown.over else _STOP_COLOURS
        self._button.configure(
            text=shown.button or "Stopping…",
            state="normal" if shown.button else "disabled",
            bg=background,
            fg=text,
            activebackground=background,
            activeforeground=text,
            disabledforeground=text,
        )
        self._draw_levels(shown.levels)
        self._draw_small()

    def _draw_small(self) -> None:
        """Say on each small button what it does now, and whether it can be pressed."""
        controls = self._shown.controls
        now = time.monotonic()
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
            button.configure(
                text=said if now < until else label,
                state="normal" if usable else "disabled",
            )

    def _draw_levels(self, levels: tuple[tuple[str, float, bool], ...]) -> None:
        """Draw a bar a side, each with its label, side by side."""
        canvas = self._meter
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        # Not on the screen yet: there is no width to share out.
        if not levels or width <= 1:
            return
        part = width / len(levels)
        track, quiet, loud_colour = _LEVEL_COLOURS
        gap = height // 3
        for index, (label, share, loud) in enumerate(levels):
            left = index * part
            text = canvas.create_text(
                left, height / 2, text=label, anchor="w", fill=_FAINT, font=_LEVEL_FONT
            )
            start = canvas.bbox(text)[2] + gap
            end = left + part - 2 * gap
            top, bottom = height / 2 - gap / 2, height / 2 + gap / 2
            canvas.create_rectangle(start, top, end, bottom, fill=track, width=0)
            if share > 0:
                canvas.create_rectangle(
                    start,
                    top,
                    start + (end - start) * share,
                    bottom,
                    fill=loud_colour if loud else quiet,
                    width=0,
                )

    def _pressed(self) -> None:
        """Stop the session, or close the window once it is over."""
        if self._over_since is not None or not live.request_stop():
            self._root.destroy()
            return
        self._asked = True
        shown = view(live.read_status(), running=True)
        self._draw(replace(shown, line="Finishing the last words…", button=""))

    def _small_pressed(self, name: str) -> None:
        """Do what a small button says, and show that it was done."""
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
            self._set_open(not self._open)
            return ""
        if name == BUTTON_COPY:
            # What is selected in the opened text, else all of the file.
            text = self._selected()
            if not text:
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
        """Lighten a small button under the mouse, when it can be pressed."""
        if str(event.widget.cget("state")) != "disabled":
            event.widget.configure(bg=_SMALL_HOVER)

    def _off_small(self, event: Any) -> None:
        """Give a small button its own colour back when the mouse leaves it."""
        event.widget.configure(bg=_SMALL_COLOURS[0])

    def _gripped(self, event: Any) -> None:
        """Note where in the window the mouse took hold of it, if on a grip.

        A press on the opened text, its scrollbar or a button is told here
        too (the window's own binding hears of all of them), and is theirs:
        a drag there selects text or moves the scrollbar, not the window.
        """
        self._held = any(event.widget is grip for grip in self._grips)
        self._grip = (
            event.x_root - self._root.winfo_x(),
            event.y_root - self._root.winfo_y(),
        )

    def _dragged(self, event: Any) -> None:
        """Move the window with the mouse that holds it by a grip."""
        if not self._held:
            return
        x, y = event.x_root - self._grip[0], event.y_root - self._grip[1]
        self._root.geometry(f"+{x}+{y}")
        # Where it is put by hand is where it stays when the text is shut.
        self._moved = (0, 0)

    def _dropped(self, _: Any) -> None:
        """Keep the place the window was left at for the next session.

        Moved only to keep the opened transcript on the screen, it is the
        place it came from that is kept.
        """
        if not self._held:
            return
        self._held = False
        left, up = self._moved
        place = f"{self._root.winfo_x() + left},{self._root.winfo_y() + up}"
        try:
            db.set_preference(PREFERENCE_AT, place)
        except Exception:
            logger.exception("The window's place could not be kept")


def main(argv: list[str] | None = None) -> int:
    """Show the window until its session is over and that has been seen.

    Args:
        argv: The session's process id, if the window is for one session
            (default: the process's own arguments).

    Returns:
        The exit code: 0, also when there is no screen to show a window on.
    """
    arguments = sys.argv[1:] if argv is None else argv
    session = int(arguments[0]) if arguments and arguments[0].isdigit() else None
    enable_file_log()
    try:
        import tkinter as tk
    except ImportError:
        logger.warning("No tkinter in this Python: the live window is not shown")
        return 0
    _sharp_text()
    try:
        _Window(tk, session).run()
    except tk.TclError as exc:
        # No display (a server, a session without a desktop).
        logger.warning("The live transcript's window could not be shown: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
