"""The small window that says a live transcript is running, with its Stop button.

A meeting's transcript runs in a process nobody sees (:mod:`live`): started
from the page it outlives the browser tab, started by an agent it has no page
at all. This window is the sign that this computer is listening: a dot, for
how long, the newest words, and Stop. Under them is what one reaches for in
the middle of a call without going to the page: Pause and Resume, a mark for
this moment, and a copy of the whole transcript. It stays on top of the other
windows, is left out of screen sharing where Windows can do that, and can be
dragged to wherever it is not in the way (it comes back there the next time).

It is a process of its own, started by the session's process (``cli.py
live``) and tied to it only through the session's state folder: it reads the
status (:func:`live.read_status`) and asks for a stop, a pause or a mark the
way any other process does (:func:`live.request_stop`). So a fault in a window
cannot end a meeting's transcript. What it shows is decided by :func:`view`,
which knows nothing of windows and is what the tests look at.
"""

import os
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any

import db
import live
import usage
from config import (
    BASE_DIR,
    LIVE_QUIET_WARNING_MINUTES,
    LIVE_WINDOW_DONE_SECONDS,
    LIVE_WINDOW_END_SECONDS,
    LIVE_WINDOW_MARGIN,
    LIVE_WINDOW_REFRESH_MS,
    LIVE_WINDOW_START_SECONDS,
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

# Where the window was dragged to, kept with the other choices in the history
# database: "x,y" of its top left corner.
PREFERENCE_AT = "live_window_at"

_BACKGROUND = "#1e2227"
_TITLE = "#f2f4f7"
_FAINT = "#8b949e"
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
# cannot be pressed just now.
_SMALL_COLOURS = ("#2b3138", "#d5dae1", "#5c6570")
_LINE_CHARACTERS = 46
_LINES = 2
# Windows: the root window of a chain, the value that leaves a window out of
# screen captures (Windows 10 2004 and later), and where the screen's usable
# part and the whole desktop of several monitors are asked for.
_GA_ROOT = 2
_WDA_EXCLUDEFROMCAPTURE = 0x11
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
            ``BUTTON_COPY``). The others are drawn but cannot be pressed.
    """

    tone: str
    title: str
    line: str
    button: str = BUTTON_STOP
    over: bool = False
    news: bool = False
    controls: tuple[str, ...] = ()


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
    # The whole text can be copied for as long as there is a file of it.
    copy = (BUTTON_COPY,) if status.get("transcript") else ()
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
        if status.get("connected") is False:
            return View(
                TONE_WARNING,
                title,
                "The connection is away: nothing is transcribed until it is back.",
                controls=controls,
            )
        if ending:
            return View(
                TONE_WARNING,
                title,
                f"No speech for {_span(quiet)}: stops by itself in {left}.",
                controls=controls,
            )
        said = _newest(status) or "Nothing has been said yet."
        return View(TONE_LISTENING, title, said, controls=controls)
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


def leave_screen_capture(root: Any) -> bool:
    """Leave a Tk window out of screen captures and screen sharing.

    The words of the meeting are in it; whoever shares a screen in that
    meeting shows the others everything else on it.

    Args:
        root: The Tk window, already on the screen.

    Returns:
        False where that is not possible (not Windows, or a Windows before
        10 version 2004); the window is then shared like any other.
    """
    user32 = _user32()
    if user32 is None:
        return False
    top = user32.GetAncestor(root.winfo_id(), _GA_ROOT)
    return bool(user32.SetWindowDisplayAffinity(top, _WDA_EXCLUDEFROMCAPTURE))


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
        self._session = session
        self._opened = time.monotonic()
        self._known = False
        self._over_since: float | None = None
        self._asked = False
        self._beat = 0
        self._grip = (0, 0)
        front = window_in_front()
        self._root = root = tk.Tk()
        root.withdraw()
        root.title("Live transcript")
        # No title bar: two lines of text do not need one, and it would be
        # the largest thing in the window.
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=_BACKGROUND, padx="8p", pady="6p")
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
        hide = tk.Label(
            top, text="✕", bg=_BACKGROUND, fg=_FAINT, cursor="hand2", padx="4p"
        )
        hide.pack(side="right")
        hide.bind("<Button-1>", lambda _: root.destroy())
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
        # The small buttons. All three are always drawn, so the window keeps
        # its size; one that has nothing to do just now cannot be pressed.
        row = tk.Frame(root, bg=_BACKGROUND)
        row.pack(fill="x", pady=("4p", 0))
        background, text, faint = _SMALL_COLOURS
        self._small: dict[str, Any] = {}
        # What a small button says for a moment after it was pressed
        # ("Copied"), and until when.
        self._done: dict[str, tuple[str, float]] = {}
        # Wide enough for whatever each one says ("Resume", "Nothing yet"), so
        # the others do not move when its words change.
        widths = {BUTTON_PAUSE: 7, BUTTON_MARK: 7, BUTTON_COPY: 10}
        for name, width in widths.items():
            button = tk.Button(
                row,
                text=name,
                width=width,
                relief="flat",
                bd=0,
                cursor="hand2",
                takefocus=0,
                font=("Segoe UI", 8),
                padx="6p",
                pady=0,
                bg=background,
                fg=text,
                activebackground=background,
                activeforeground=text,
                disabledforeground=faint,
                command=lambda name=name: self._small_pressed(name),
            )
            button.pack(side="left", padx=(0, "4p"))
            self._small[name] = button
        root.update_idletasks()
        # Longer text goes on to the next line instead of being cut off.
        self._line.configure(wraplength=self._line.winfo_reqwidth())
        for widget in (root, top, row, self._dot, self._title, self._line):
            widget.bind("<ButtonPress-1>", self._gripped)
            widget.bind("<B1-Motion>", self._dragged)
            widget.bind("<ButtonRelease-1>", self._dropped)
        self._draw(View(TONE_WAITING, "Live transcript", "Starting…"))
        root.update_idletasks()
        size = (root.winfo_reqwidth(), root.winfo_reqheight())
        try:
            stored = db.get_preferences().get(PREFERENCE_AT)
        except Exception:
            stored = None
        x, y = placed_at(stored, size, _work_area(root), _desktop(root))
        root.geometry(f"+{x}+{y}")
        root.deiconify()
        root.update_idletasks()
        leave_the_keyboard(root, front)
        if not leave_screen_capture(root):
            logger.info("The live transcript's window is not hidden from sharing")
        self._tick()

    def run(self) -> None:
        """Stay on the screen until there is nothing left to show."""
        self._root.mainloop()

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
        shown = view(status, running)
        if self._asked and not shown.over:
            shown = replace(shown, line="Finishing the last words…", button="")
        self._draw(shown)
        if not shown.over:
            return False
        if self._over_since is None:
            self._over_since = now
            self._stay_on_screen()
        return not shown.news and now - self._over_since >= LIVE_WINDOW_END_SECONDS

    def _stay_on_screen(self) -> None:
        """Move the window up when a longer text made it reach under the screen."""
        root = self._root
        root.update_idletasks()
        bottom = _desktop(root)[3]
        over = root.winfo_y() + root.winfo_reqheight() - bottom
        if over > 0:
            root.geometry(f"+{root.winfo_x()}+{root.winfo_y() - over}")

    def _draw(self, shown: View) -> None:
        """Put a view into the widgets."""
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
        now = time.monotonic()
        for name, button in self._small.items():
            # Pause and Resume share a place.
            label = name
            if name == BUTTON_PAUSE and BUTTON_RESUME in shown.controls:
                label = BUTTON_RESUME
            said, until = self._done.get(name, ("", 0.0))
            button.configure(
                text=said if now < until else label,
                state="normal" if label in shown.controls else "disabled",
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
        """Pause or resume the session, mark this moment, or copy the transcript.

        Returns:
            What the button says for a moment afterwards; empty when what
            changed shows by itself (Pause becomes Resume).
        """
        if name == BUTTON_MARK:
            return "Marked" if live.request_mark() else ""
        if name == BUTTON_COPY:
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

    def _gripped(self, event: Any) -> None:
        """Note where in the window the mouse took hold of it."""
        self._grip = (
            event.x_root - self._root.winfo_x(),
            event.y_root - self._root.winfo_y(),
        )

    def _dragged(self, event: Any) -> None:
        """Move the window with the mouse."""
        x, y = event.x_root - self._grip[0], event.y_root - self._grip[1]
        self._root.geometry(f"+{x}+{y}")

    def _dropped(self, _: Any) -> None:
        """Keep the place the window was left at for the next session."""
        place = f"{self._root.winfo_x()},{self._root.winfo_y()}"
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
