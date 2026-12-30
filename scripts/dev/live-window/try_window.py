"""Try the live transcript's small window on a made-up session, with pictures.

No sound, no network, no mouse and no keyboard. A child process is the
session: it holds the session's lock and writes a status twice a second, as a
running session does. This process builds the real window
(``live_window._Window``) and calls the methods its buttons call: open, the
menu, a hint, a pull by an edge; then it hides the window, as ✕ does, and has
another process ask it back, as the Live tab's button does. After each step it
saves a picture and notes how wide the window and its row are.

Everything goes to a new folder under the system's temporary folder:
``DATA_DIR``, ``TEMP_DIR`` and ``UPLOAD_DIR`` are set before any of the app's
code is imported, and the run refuses to go on if the app does not follow
them. The real history (confidential meetings) is never opened.

    uv run --no-sync python scripts/dev/live-window/try_window.py --out <folder>
        [--kept-size 427,290] [--open] [--corner 1600,400] [--code <folder>]
        [--stay]

``--kept-size`` is ``live_window_size`` as the owner's database has it. Read
it there first, read-only, and try with it: the fix of 2026-12-15 was tried
with nothing kept, and the fault came back on 2026-12-28 through a kept size.
``--open`` starts with the transcript open, as ``live_window_open`` = on does:
that fault showed only so (the window opens while the session still connects).
``--code`` is where the app's modules are imported from. Another copy of the
code (``git archive HEAD | tar -x -C <folder>``) shows how the window was
before a change; the figures of the two runs are the before and the after.
``--stay`` tries the window that stands with the app instead: the row with
Start while nothing runs, the last sessions under its arrow (three made-up
ones), a press on Start (which starts the made-up session), that session's
end, and the row with Start again.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
_SCRATCH = "V2T_TRY_WINDOW_SCRATCH"
# How long the made-up session says it is still connecting (the row then
# says "Live transcript", which is wider than a time), and how long it runs.
_CONNECTING_SECONDS = 3.0
_SESSION_SECONDS = 24.0
# The same for the session that Start in the standing window starts.
_STARTED_SECONDS = 9.0
# The last sessions the standing window lists: title, minutes.
_PAST = (("Price list for January", 42.0), ("", 6.5), ("Weekly call", 31.0))
_TRANSCRIPT = (
    "(0:04) Them: Good afternoon, can everybody hear me well?\n\n"
    "(0:09) Me: Yes, we hear you. Shall we start with the plan for January?\n\n"
    "(0:21) Them: Let us do that. The first item is the new price list, "
    "which goes out on the fifth.\n\n"
    "(0:38) Me: Fine. I will send the draft by Wednesday.\n"
)


@dataclass
class _At:
    """Where the mouse would be: all that a pull's handlers read of an event."""

    x_root: int
    y_root: int
    widget: object = None


def _scratch(code: Path) -> Path:
    """Point the app at a scratch folder and at the code to try; return the folder.

    Args:
        code: Where the app's modules are imported from.

    Returns:
        The scratch folder: a new one, or the one the parent process made.
    """
    folder = Path(os.environ.get(_SCRATCH) or tempfile.mkdtemp(prefix="v2t-window-"))
    os.environ[_SCRATCH] = str(folder)
    for name in ("data", "temp", "upload"):
        os.environ[f"{name.upper()}_DIR"] = str(folder / name)
    sys.path.insert(0, str(code))
    from config import get_settings

    settings = get_settings()
    for used in (settings.data_dir, settings.temp_dir, settings.upload_dir):
        if folder not in Path(used).parents:
            sys.exit(f"The app would write to {used}, not to {folder}: stopped.")
    return folder


def _hold(seconds: float) -> None:
    """Be the made-up session: hold its lock and write a status until time is up.

    Args:
        seconds: For how long.
    """
    import checkpoints
    import live
    from config import LIVE_LOCK_FILENAME, get_settings

    folder = get_settings().live_state_dir
    folder.mkdir(parents=True, exist_ok=True)
    transcript = folder / "live 2026-12-28 18-30-00.txt"
    transcript.write_text(_TRANSCRIPT, encoding="utf-8")

    def say(state: str, passed: float) -> None:
        live._write_status(
            {
                "state": state,
                "pid": os.getpid(),
                "connected": True,
                "transcript": str(transcript),
                "seconds": 58 + passed,
                "seconds_sent": 58 + passed,
                "paragraphs": 4,
                "cost_usd": 0.01,
                "last": "(0:38) Me: Fine. I will send the draft by Wednesday.",
                "tail": "",
                "quiet_seconds": 3,
                "quiet_stop_minutes": 10.0,
                "message": "",
                "levels": {live.SIDE_SPEAKERS: -16.0, live.SIDE_MICROPHONE: -31.0},
            },
            sure=True,
        )

    with (folder / LIVE_LOCK_FILENAME).open("a+b") as lock:
        if not checkpoints.try_lock(lock):
            sys.exit("Another made-up session holds the lock.")
        started = time.monotonic()
        while (passed := time.monotonic() - started) < seconds:
            connecting = passed < _CONNECTING_SECONDS
            say(live.STATE_STARTING if connecting else live.STATE_RUNNING, passed)
            time.sleep(0.5)
        say(live.STATE_STOPPED, seconds)


def _keep(kept_size: str, corner: str, open_: bool) -> None:
    """Keep the window's choices in the scratch database, as the owner's has them.

    Args:
        kept_size: ``live_window_size`` to start with; empty for none.
        corner: ``live_window_corner``: where the window's upper right corner is.
        open_: The transcript was left open (``live_window_open`` = on).
    """
    import db
    import live
    import live_window

    db.init_db()
    kept = {
        # In captures, so that a picture can be taken; no shortcut, since the
        # owner's own window may hold it.
        live.PREFERENCE_WINDOW_PRIVATE: live.WINDOW_OFF,
        live.PREFERENCE_WINDOW_HOTKEY: "",
        live_window.PREFERENCE_OPEN: live.WINDOW_ON if open_ else live.WINDOW_OFF,
        live_window.PREFERENCE_SIZE: kept_size,
        live_window.PREFERENCE_CORNER: corner,
    }
    for key, value in kept.items():
        db.set_preference(key, value)


def _box(widget: Any) -> tuple[int, int, int, int]:
    """Return where a widget is on the screen: left, top, right, bottom."""
    left, top = widget.winfo_rootx(), widget.winfo_rooty()
    return left, top, left + widget.winfo_width(), top + widget.winfo_height()


def _camera(window: Any, out: Path, facts: list[str]) -> Callable[..., None]:
    """Return what saves a picture of the window and notes its widths.

    Args:
        window: The window.
        out: Where the pictures go.
        facts: Where a line for each picture is added.
    """
    from PIL import ImageGrab

    root = window._root
    out.mkdir(parents=True, exist_ok=True)

    def snap(name: str, *with_: Any) -> None:
        root.update()
        boxes = [_box(widget) for widget in (root, *with_)]
        frame = (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
        ImageGrab.grab(bbox=frame, all_screens=True).save(out / f"{name}.png")
        facts.append(
            f"{name}: window {root.winfo_width()}x{root.winfo_height()}, "
            f"row {window._head.winfo_reqwidth()}, "
            f"right side at {root.winfo_rootx() + root.winfo_width()}, "
            f"pulled wide {getattr(window, '_wide_by_hand', '-')}"
        )

    return snap


def _drive_standing(
    out: Path, kept_size: str, corner: str, open_: bool, session: list[str]
) -> list[str]:
    """Walk the window that stands with the app through a session and back.

    Args:
        out: Where the pictures go.
        kept_size: ``live_window_size`` to start with; empty for none.
        corner: ``live_window_corner``: where the window's upper right corner is.
        open_: The transcript was left open (``live_window_open`` = on).
        session: The command that is the made-up session Start starts.

    Returns:
        A line a step: how wide the window and its row were, and what it showed.
    """
    import tkinter as tk

    import db
    import live
    import live_window
    from config import LIVE_MODEL

    _keep(kept_size, corner, open_)
    for title, minutes in _PAST:
        db.add_transcription(
            filename="live 2026-12-28 18-30-00.txt",
            source_type="audio",
            model=LIVE_MODEL,
            with_timestamps=True,
            transcript=_TRANSCRIPT,
            duration_minutes=minutes,
            title=title or None,
        )
    started: list[subprocess.Popen[bytes]] = []

    def start_session() -> None:
        # What Start would start, made up: no sound and no network. As the
        # real start does, it answers once the session holds its lock.
        started.append(subprocess.Popen(session))
        deadline = time.monotonic() + 15
        while not live.is_running() and time.monotonic() < deadline:
            time.sleep(0.2)

    live_window.start_session = start_session
    live_window._sharp_text()
    window = live_window._Window(tk, None, None, True)
    root = window._root
    facts: list[str] = []
    snap = _camera(window, out, facts)
    arrow = window._small[live_window.BUTTON_OPEN]

    def said(name: str) -> None:
        shown = window._shown
        facts.append(
            f"{name}: title {live_window.brief(shown)!r}, button {shown.button!r}, "
            f"line {shown.line!r}, idle {window._idle}, open {window._open}, "
            f"at {window._at}"
        )

    def look(name: str, *with_: Any) -> None:
        snap(name, *with_)
        said(name)

    def hint() -> None:
        window._hint_show(window._button)
        root.after(300, lambda: (look("s1-hint-start", window._hint.widget), off()))

    def off() -> None:
        window._hint_off()

    def menu() -> None:
        window._menu_pressed()
        root.after(300, lambda: (look("s4-menu", window._menu.widget), menu_off()))

    def menu_off() -> None:
        window._menu.hide()

    def choose() -> None:
        window._past_chosen(live.past_sessions(1)[0])

    def end() -> None:
        for process in started:
            process.wait()
        # A corner kept anew: somebody took the window by its row meanwhile,
        # and the places above are theirs, not the window's own.
        now_at = db.get_preferences().get(live_window.PREFERENCE_CORNER)
        if now_at != corner:
            facts.append(f"dragged with the mouse during the run, to {now_at}")
        root.destroy()

    # After the press on Start the window is followed by what it shows: the
    # session connects, listens, is over, and the row with Start is back.
    stages: list[tuple[str, Callable[[], bool], tuple[Any, ...]]] = [
        ("s6-connecting", lambda: not window._idle, ()),
        (
            "s7-listening",
            lambda: window._shown.tone == live_window.TONE_LISTENING,
            (arrow,),
        ),
        # Start is back at once, with how the session ended under the row;
        # those words go after a few seconds.
        ("s8-ended", lambda: window._idle and bool(window._shown.line), ()),
        ("s9-ready-again", lambda: window._idle and not window._shown.line, ()),
    ]
    began = [0.0]

    def follow() -> None:
        name, reached, with_ = stages[0]
        if reached():
            stages.pop(0)
            look(name, *with_)
            facts.append(f"{name}: {time.monotonic() - began[0]:.1f} s after Start")
        if not stages:
            root.after(300, end)
        elif time.monotonic() - began[0] > 60:
            facts.append(f"never reached: {stages[0][0]}")
            root.after(300, end)
        else:
            root.after(200, follow)

    def press_start() -> None:
        began[0] = time.monotonic()
        window._pressed()
        root.after(200, lambda: look("s5-starting"))
        root.after(400, follow)

    def arrow_pressed() -> None:
        window._small_pressed(live_window.BUTTON_OPEN)

    # Open or shut is one kept choice: the last sessions are opened for their
    # pictures, and shut again where the window was to be shut.
    steps: list[tuple[int, Callable[[], object]]] = [
        (300, lambda: look("s0-ready")),
        (700, hint),
        (1500, lambda: window._open or arrow_pressed()),
        (2000, lambda: look("s2-last-sessions")),
        (2300, choose),
        (2800, lambda: look("s3-one-of-them")),
        (3100, lambda: window._past_chosen()),
        (3400, lambda: open_ or arrow_pressed()),
        (3800, menu),
        (4600, press_start),
    ]
    for after, step in steps:
        root.after(after, step)
    window.run()
    return facts


def _drive(out: Path, kept_size: str, corner: str, open_: bool) -> list[str]:
    """Build the window, walk it through its states, save a picture of each.

    Args:
        out: Where the pictures go.
        kept_size: ``live_window_size`` to start with; empty for none.
        corner: ``live_window_corner``: where the window's upper right corner is.
        open_: Start with the transcript open (``live_window_open`` = on).

    Returns:
        A line a step: how wide the window and its row were.
    """
    import tkinter as tk

    import live_window

    _keep(kept_size, corner, open_)
    live_window._sharp_text()
    window = live_window._Window(tk, None)
    root = window._root
    facts: list[str] = []
    snap = _camera(window, out, facts)
    box = _box

    def menu() -> None:
        window._menu_pressed()
        root.after(300, lambda: (snap("3-menu", window._menu.widget), menu_off()))

    def menu_off() -> None:
        facts.append(f"menu: dots at {box(window._dots)[:2]}, menu {window._menu.box}")
        window._menu.hide()

    def hint() -> None:
        window._hint_show(window._small[live_window.BUTTON_OPEN])
        root.after(300, lambda: (snap("4-hint", window._hint.widget), hint_off()))

    def hint_off() -> None:
        window._hint_off()

    def pull(by: int, name: str) -> None:
        # By the left edge, as the mouse would: so many pixels to the left.
        x, y = root.winfo_rootx(), root.winfo_rooty() + 100
        window._pull_begun(_At(x, y), -1, 0)
        window._pulled(_At(x - by, y))
        window._pull_done(None)
        root.after(300, lambda: snap(name))

    def ask_back() -> None:
        # Hidden, as ✕ leaves it, then asked back by another process. The
        # code from before 2026-12-29 has no `show`.
        if not hasattr(live_window, "show"):
            facts.append("asked back: this code cannot be asked")
            root.destroy()
            return
        window._hide()
        asker = "import sys, live_window; live_window.show(int(sys.argv[1]))"
        subprocess.run(
            [sys.executable, "-c", asker, str(window._session)],
            cwd=Path(live_window.__file__).parent,
            check=False,
        )
        root.after(1800, asked)

    def asked() -> None:
        facts.append(f"asked back: hidden {window._hidden}")
        if not window._hidden:
            snap("9-asked-back")
        root.after(300, root.destroy)

    steps: list[tuple[int, Callable[[], object]]] = [
        (300, lambda: snap("0-connecting")),
        (5500, lambda: snap("1-listening")),
        (6000, lambda: window._open or window._set_open(True)),
        (6500, lambda: snap("2-open")),
        (7000, menu),
        (8000, hint),
        (9000, lambda: pull(150, "5-pulled-wider")),
        (10000, lambda: window._set_open(False)),
        (10500, lambda: snap("6-shut-after-pull")),
        (11000, lambda: window._set_open(True)),
        (11500, lambda: snap("7-open-again")),
        (12000, lambda: pull(-400, "8-pulled-back")),
        # The last one: it ends the run once the window has answered.
        (13000, ask_back),
    ]
    for after, step in steps:
        root.after(after, step)
    window.run()
    return facts


def main() -> int:
    """Run the made-up session and the window; say what was seen.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="where the pictures go")
    parser.add_argument(
        "--kept-size", default="", help="live_window_size to start with"
    )
    parser.add_argument("--open", action="store_true", help="start with it open")
    parser.add_argument("--corner", default="1600,400", help="the upper right corner")
    parser.add_argument("--code", type=Path, default=REPO, help="the app's code to try")
    parser.add_argument(
        "--stay", action="store_true", help="the window that stands with the app"
    )
    parser.add_argument("--hold", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    # A console that is not UTF-8 would stop at the first sign it has not got.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder = _scratch(args.code.resolve())
    if args.hold:
        _hold(args.hold)
        return 0
    if not args.out:
        parser.error("--out is needed")
    command = [sys.executable, __file__, "--code", str(args.code)]
    if args.stay:
        # No session until Start is pressed in the window.
        made_up = [*command, "--hold", str(_STARTED_SECONDS)]
        try:
            facts = _drive_standing(
                args.out, args.kept_size, args.corner, args.open, made_up
            )
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        sys.stdout.write("\n".join([*facts, f"pictures: {args.out}"]) + "\n")
        return 0
    session = subprocess.Popen([*command, "--hold", str(_SESSION_SECONDS)])
    try:
        time.sleep(1.0)
        facts = _drive(args.out, args.kept_size, args.corner, args.open)
    finally:
        session.terminate()
        session.wait()
        shutil.rmtree(folder, ignore_errors=True)
    sys.stdout.write("\n".join([*facts, f"pictures: {args.out}"]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
