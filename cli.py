"""The app from the command line: the same run as the page, without the page.

Made for scripts and AI agents (Claude Code): one command per recording, one
JSON object on standard output, progress on standard error.

    python cli.py transcribe "C:/Meetings/2026-11-05 14-03-25.mkv"
    python cli.py estimate   "C:/Meetings/2026-11-05 14-03-25.mkv"
    python cli.py latest     "C:/Meetings"
    python cli.py pending    "C:/Meetings"
    python cli.py history    --name "2026-11-05"
    python cli.py rename     "14-03-25.mkv" "C:/Meetings/14-03-25 - daily.mkv"
    python cli.py live       --language sr --language en

``transcribe`` does what Start does on the page (:func:`runs.run`): the same
engines, saved parts, guards, cost record and History row. The transcript is
then put beside the recording as ``transcript_<its name>.txt``. Exit codes: 0
done, 1 failed, 3 stopped part-way (run the same command again — saved parts
are not paid for twice), 4 not started (the transcript exists, the estimate
is over the limit and ``--yes`` was not given, or ``rename`` found no History
entry of that name); 2 is argparse's for a bad command line.

``history`` and ``rename`` look after History, not recordings: when a
recording is renamed or moved after its run (a description added to its name),
``rename`` gives its History entries the new name, so the list shows what the
folder shows. A live transcript has no recording: its entry is named after
its own ``.txt`` file, and is renamed from that name to another.

``live`` writes out what is said while it is said (:mod:`live`): it listens to
this computer's sound until ``live --stop`` (from any other terminal) or
Ctrl+C, or until nothing has been said for some minutes, appending each
finished stretch of speech to a text file; ``live --status`` says whether a
session runs and where its text is. ``live --detach`` starts the session as a
process of its own and returns, ``live --wait`` returns when the session has
ended, with its result, and ``live --check`` says whether the speakers and the
microphone give any sound. While a session runs, ``live --pause`` makes it hear
nothing until ``live --resume``, and ``live --mark`` puts a line into its
transcript at this moment.
"""

import argparse
import importlib.util
import json
import shutil
import signal
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import audio
import checkpoints
import db
import live
import live_window
import recordings
from config import (
    CLI_ENGINES,
    CLI_LATEST_COUNT,
    CLI_MAX_COST_USD,
    DEFAULT_FRAME_DETAIL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_MODEL,
    DEFAULT_TITLE_MODEL,
    DEFAULT_VERIFY_MODEL,
    DEFAULT_VISION_MODEL,
    FRAME_INTERVAL_MAX_SECONDS,
    FRAME_INTERVAL_MIN_SECONDS,
    FRAME_MAX_INTERVAL_SECONDS,
    LIVE_ANSWER_WAIT_SECONDS,
    LIVE_CHECK_SECONDS,
    LIVE_DELAYS,
    LIVE_LANGUAGES,
    LIVE_MAX_MINUTES,
    LIVE_MODEL,
    LIVE_PARAGRAPH_PAUSE_MAX,
    LIVE_PARAGRAPH_PAUSE_MIN,
    LIVE_SOURCE_CAPTURE,
    LIVE_SOURCE_FILE,
    LOCAL_MODELS,
    PROVIDER_LOCAL,
    PROVIDER_OPENAI,
    RECORDING_PROBE_LIMIT,
    TIMESTAMP_MODELS,
    TITLE_MODE_APPEND,
    TITLE_MODE_OFF,
    TITLE_MODELS,
    TITLE_MODES,
    TRANSCRIPTION_MODELS,
    VISION_MODELS,
    get_settings,
)
from exceptions import AppError, CommandError
from logger import enable_file_log, get_logger

logger = get_logger(__name__)


def _on_first_use(name: str) -> ModuleType:
    """Return one of the app's modules, loaded only when something of it is used.

    ``live`` is started while someone waits for it to listen, and needs none of
    what a recording's run needs. Loading that anyway took 1.7 of the 2.3
    seconds this module took to load, nearly all of it OpenAI's library
    (measured 2026-12-29).

    Args:
        name: The module's name.

    Returns:
        The module; its code runs at the first use of one of its names.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.find_spec(name)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(name=name)
    spec.loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Not at the top with the others: see _on_first_use. Nothing at this module's
# top level may use them, or they are loaded at once after all.
runs = _on_first_use("runs")
titles = _on_first_use("titles")

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_PARTIAL = 3
EXIT_NOT_STARTED = 4


def _say(message: str) -> None:
    """Write one line for whoever watches the run (standard error)."""
    sys.stderr.write(f"{message}\n")
    sys.stderr.flush()


def _emit(payload: dict[str, Any]) -> None:
    """Write the command's one result object (standard output)."""
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def _seconds(text: str) -> int:
    """Read a moment of a recording: seconds, ``M:SS`` or ``H:MM:SS``.

    Args:
        text: What was typed after ``--from`` or ``--to``.

    Returns:
        The moment in whole seconds.

    Raises:
        argparse.ArgumentTypeError: If the text is none of those.
    """
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a time: write seconds, M:SS or H:MM:SS"
        )
    total = 0
    for part in parts:
        total = total * 60 + int(part)
    return total


def _parser() -> argparse.ArgumentParser:
    """Build the command line.

    Returns:
        The parser, with one sub-command per thing the app can be asked.
    """
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Transcribe recordings without the page; answers in JSON.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add_run_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("recording", type=Path, help="a video or audio file")
        command.add_argument(
            "--engine",
            choices=list(CLI_ENGINES),
            default="openai",
            help="openai (paid, default) or local (free, on this computer)",
        )
        command.add_argument(
            "--model",
            help=f"default: {DEFAULT_MODEL} for openai, "
            f"{DEFAULT_LOCAL_MODEL} for local",
        )
        command.add_argument(
            "--from", dest="start", type=_seconds, help="leave out what is before"
        )
        command.add_argument(
            "--to", dest="end", type=_seconds, help="leave out what is after"
        )
        command.add_argument(
            "--screens",
            action="store_true",
            help="describe what a video shows (OpenAI, paid) beside the speech",
        )
        command.add_argument(
            "--screens-every",
            type=int,
            default=int(FRAME_MAX_INTERVAL_SECONDS),
            metavar="SECONDS",
            help="look at the screen at least this often (default: %(default)s)",
        )
        command.add_argument(
            "--screens-model", choices=VISION_MODELS, default=DEFAULT_VISION_MODEL
        )

    transcribe = commands.add_parser(
        "transcribe", help="transcribe one recording and put the text beside it"
    )
    add_run_options(transcribe)
    transcribe.add_argument(
        "--srt", action="store_true", help="also write subtitles (.srt)"
    )
    transcribe.add_argument(
        "--verify",
        nargs="?",
        const=DEFAULT_VERIFY_MODEL,
        metavar="LOCAL_MODEL",
        help="check an OpenAI transcript against a local Whisper pass",
    )
    transcribe.add_argument(
        "--batched", action="store_true", help="decode the local pass in batches"
    )
    transcribe.add_argument(
        "--title",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ask for an AI title (default: the setting chosen on the page)",
    )
    transcribe.add_argument(
        "--out-dir", type=Path, help="default: the recording's own folder"
    )
    transcribe.add_argument(
        "--overwrite", action="store_true", help="replace an existing transcript"
    )
    transcribe.add_argument(
        "--max-cost",
        type=float,
        default=CLI_MAX_COST_USD,
        metavar="USD",
        help="refuse an OpenAI run estimated above this (default: %(default)s)",
    )
    transcribe.add_argument(
        "--yes", action="store_true", help="run whatever the estimate says"
    )

    estimate = commands.add_parser(
        "estimate", help="say how long a recording is and what a run would cost"
    )
    add_run_options(estimate)

    latest = commands.add_parser("latest", help="list a folder's newest recordings")
    latest.add_argument("folder", type=Path)
    latest.add_argument("--count", type=int, default=CLI_LATEST_COUNT)

    pending = commands.add_parser(
        "pending", help="list a folder's recordings that have no transcript yet"
    )
    pending.add_argument("folder", type=Path)

    history = commands.add_parser(
        "history", help="list History entries, newest first (reads, changes nothing)"
    )
    history.add_argument(
        "--count",
        type=int,
        default=CLI_LATEST_COUNT,
        help="how many at most, 0 for all (default: %(default)s)",
    )
    history.add_argument(
        "--name", metavar="TEXT", help="only recordings whose name contains this"
    )

    rename = commands.add_parser(
        "rename",
        help="after a recording (or a live transcript's .txt file) was renamed "
        "or moved, give its History entries the new name",
    )
    rename.add_argument(
        "old",
        help="the recording's old name or path (as History knows it); for a "
        "live transcript, its .txt file's",
    )
    rename.add_argument("new", help="its new name, or its new path (which must exist)")
    rename.add_argument(
        "--id",
        dest="ids",
        type=int,
        action="append",
        metavar="ROW",
        help="only this History entry (repeat for several); default: every "
        "entry with the old name",
    )
    rename.add_argument(
        "--dry-run", action="store_true", help="say what would change, change nothing"
    )

    live_command = commands.add_parser(
        "live",
        help="write out what is said while it is said, until `live --stop` or Ctrl+C",
    )
    live_command.add_argument(
        "--stop", action="store_true", help="ask the running session to finish"
    )
    live_command.add_argument(
        "--status",
        action="store_true",
        help="say whether a session is running and where its text is",
    )
    live_command.add_argument(
        "--detach",
        action="store_true",
        help="start the session as a process of its own and return once it is "
        "up: it then outlives this terminal (`live --wait` returns when it ends)",
    )
    live_command.add_argument(
        "--wait",
        action="store_true",
        help="return when the running session has ended, with its result "
        "(with --stop: ask it to finish first)",
    )
    live_command.add_argument(
        "--check",
        action="store_true",
        help=f"listen for {LIVE_CHECK_SECONDS:g} seconds and say what the speakers "
        "and the microphone give; nothing is sent anywhere",
    )
    live_command.add_argument(
        "--pause",
        action="store_true",
        help="make the running session hear nothing until `live --resume`: it "
        "goes on running and keeping time, and the transcript says where",
    )
    live_command.add_argument(
        "--resume",
        action="store_true",
        help="let a paused session listen again",
    )
    live_command.add_argument(
        "--mark",
        nargs="?",
        const="",
        metavar="TEXT",
        help="put a line into the running session's transcript at this moment "
        "(`📌 (12:34) Marked.`), with these words beside it if any are given",
    )
    live_command.add_argument(
        "--change-paragraph-pause",
        type=float,
        metavar="SECONDS",
        help="make the running session end its paragraphs after this long a "
        f"pause from now on, {LIVE_PARAGRAPH_PAUSE_MIN:g} to "
        f"{LIVE_PARAGRAPH_PAUSE_MAX:g} (to start one with it: --paragraph-pause)",
    )
    live_command.add_argument(
        "--from-file",
        type=Path,
        metavar="RECORDING",
        help="play this recording at real speed instead of listening to the computer",
    )
    live_command.add_argument(
        "--language",
        dest="languages",
        action="append",
        metavar="CODE",
        help="a language spoken in the meeting, e.g. sr; repeat for several "
        "(default: the page's Settings, else LIVE_LANGUAGES, else any language)",
    )
    live_command.add_argument(
        "--keyword",
        dest="keywords",
        action="append",
        metavar="TERM",
        help="a name or term the model should recognise; repeat for several "
        "(default: the page's Settings, else LIVE_KEYWORDS)",
    )
    live_command.add_argument(
        "--any-language",
        action="store_true",
        help="let the model recognise the language, whatever the settings say",
    )
    live_command.add_argument(
        "--no-keywords",
        action="store_true",
        help="give the model no names or terms, whatever the settings say",
    )
    live_command.add_argument(
        "--prompt",
        metavar="TEXT",
        help="a sentence about the meeting (default: LIVE_PROMPT)",
    )
    live_command.add_argument(
        "--delay",
        choices=LIVE_DELAYS,
        help="sooner text against fewer wrong words "
        "(default: the page's Settings, else LIVE_DELAY)",
    )
    live_command.add_argument(
        "--who",
        action=argparse.BooleanOptionalAction,
        help="mark each paragraph with who spoke, Me (the microphone) or Them "
        "(the speakers); needs both devices "
        "(default: the page's Settings, else LIVE_WHO, else on)",
    )
    live_command.add_argument(
        "--paragraph-pause",
        type=float,
        metavar="SECONDS",
        help="a paragraph ends after this long a pause in the speech, "
        f"{LIVE_PARAGRAPH_PAUSE_MIN:g} to {LIVE_PARAGRAPH_PAUSE_MAX:g} "
        "(default: the page's Settings, else LIVE_PARAGRAPH_PAUSE, else 1)",
    )
    live_command.add_argument(
        "--no-microphone",
        action="store_true",
        help="listen only to what the speakers play",
    )
    live_command.add_argument(
        "--out",
        type=Path,
        metavar="FILE",
        help="where the text goes (default: data/live/live <date> <time>.txt)",
    )
    live_command.add_argument(
        "--no-history",
        action="store_true",
        help="do not add the finished transcript to the app's History",
    )
    live_command.add_argument(
        "--quiet",
        action="store_true",
        help="do not repeat each paragraph on standard error (the file has them)",
    )
    live_command.add_argument(
        "--max-minutes",
        type=float,
        default=LIVE_MAX_MINUTES,
        metavar="N",
        help="stop by itself after this long (default: %(default)g; 0: no limit)",
    )
    live_command.add_argument(
        "--stop-after-quiet",
        type=float,
        metavar="MINUTES",
        help="stop by itself once nothing has been said for this long; 0: never "
        "(default: the page's Settings, else LIVE_QUIET_STOP_MINUTES, else 10)",
    )
    live_command.add_argument(
        "--window",
        action=argparse.BooleanOptionalAction,
        help="show the small window with Stop while the session runs "
        "(default: the page's Settings, else LIVE_WINDOW, else on)",
    )
    live_command.add_argument(
        "--title",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ask for an AI title when the session ends "
        "(default: the setting chosen on the page)",
    )
    return parser


def _local_installed() -> bool:
    """Return True when the offline engine (faster-whisper) is installed."""
    return importlib.util.find_spec("faster_whisper") is not None


def _existing_recording(path: Path) -> Path:
    """Return the recording's full path, or refuse a file the app cannot take."""
    recording = path.expanduser().resolve()
    if not recording.is_file():
        raise CommandError(f"There is no file {recording}.")
    if runs.source_type(recording) is None:
        raise CommandError(f"{recording.name} is not a supported video or audio file.")
    return recording


def _engine_and_model(args: argparse.Namespace) -> tuple[str, str]:
    """Return the engine and model asked for, checked against what exists."""
    provider = CLI_ENGINES[args.engine]
    if provider == PROVIDER_LOCAL:
        offered, default = list(LOCAL_MODELS), DEFAULT_LOCAL_MODEL
        if not _local_installed():
            raise CommandError(
                "The local engine is not installed: run `uv sync --extra local`."
            )
    else:
        offered, default = TRANSCRIPTION_MODELS, DEFAULT_MODEL
    model = args.model or default
    if model not in offered:
        raise CommandError(
            f"{model!r} is not a model of the {args.engine} engine: "
            f"choose from {', '.join(offered)}."
        )
    return provider, model


def _span(args: argparse.Namespace, length: float | None) -> tuple[int, int] | None:
    """Return the stretch of the recording asked for, or ``None`` for all of it."""
    if args.start is None and args.end is None:
        return None
    if args.end is None and length is None:
        raise CommandError(
            "The recording does not say how long it is: give --to as well."
        )
    start = args.start or 0
    end = args.end if args.end is not None else int(length or 0) + 1
    if length is not None:
        end = min(end, int(length) + 1)
    if start >= end:
        raise CommandError("--from must be earlier than --to and inside the recording.")
    return start, end


def _visual(args: argparse.Namespace, kind: str) -> dict[str, Any] | None:
    """Return the on-screen context settings asked for, if any."""
    if not args.screens:
        return None
    if kind != "video":
        raise CommandError("--screens needs a video: an audio file shows nothing.")
    if (
        not FRAME_INTERVAL_MIN_SECONDS
        <= args.screens_every
        <= (FRAME_INTERVAL_MAX_SECONDS)
    ):
        raise CommandError(
            f"--screens-every takes {FRAME_INTERVAL_MIN_SECONDS} to "
            f"{FRAME_INTERVAL_MAX_SECONDS} seconds."
        )
    return {
        "model": args.screens_model,
        "detail": DEFAULT_FRAME_DETAIL,
        "interval": float(args.screens_every),
    }


def _plan(args: argparse.Namespace, to_run: bool) -> dict[str, Any]:
    """Work out what a run of this command line would do, before any of it.

    Args:
        args: The parsed command line.
        to_run: True when the run follows, so a missing OpenAI key is refused
            here; an estimate needs none.

    Returns:
        ``recording``, ``kind``, ``provider``, ``model``, ``length`` (seconds
        or ``None``), ``span``, ``visual`` and ``estimate`` (USD or ``None``).
    """
    missing = audio.missing_tools()
    if missing:
        raise CommandError(audio.missing_tools_message(missing))
    recording = _existing_recording(args.recording)
    kind = runs.source_type(recording) or "audio"
    provider, model = _engine_and_model(args)
    length = recordings.duration(recording)
    span = _span(args, length)
    visual = _visual(args, kind)
    key = get_settings().openai_api_key
    if to_run and (provider == PROVIDER_OPENAI or visual) and not key:
        raise CommandError(
            "No OpenAI API key: set OPENAI_API_KEY in the app's .env file, "
            "or use --engine local."
        )
    seconds = float(span[1] - span[0]) if span else length
    return {
        "recording": recording,
        "kind": kind,
        "provider": provider,
        "model": model,
        "length": length,
        "span": span,
        "visual": visual,
        "seconds": seconds,
        "estimate": runs.estimate_cost(seconds, provider, model, visual),
    }


def _plan_summary(plan: dict[str, Any], engine: str) -> dict[str, Any]:
    """Return the part of a plan that every answer about a run carries."""
    return {
        "recording": str(plan["recording"]),
        "source_type": plan["kind"],
        "engine": engine,
        "model": plan["model"],
        "duration_seconds": plan["length"],
        "span": list(plan["span"]) if plan["span"] else None,
        "screens": plan["visual"],
        "estimated_cost_usd": plan["estimate"],
    }


def _title_setting(choice: bool | None) -> tuple[str, str]:
    """Return the AI title mode and model for a run from the command line.

    Args:
        choice: ``--title`` (True), ``--no-title`` (False) or neither (the
            setting chosen on the page, kept in the history database).

    Returns:
        The mode (a ``TITLE_MODES`` key) and the chat model.
    """
    stored = db.get_preferences()
    mode = stored.get("title_mode")
    if mode not in TITLE_MODES:
        mode = TITLE_MODE_OFF
    model = stored.get("title_model")
    if model not in TITLE_MODELS:
        model = DEFAULT_TITLE_MODEL
    if choice is False:
        mode = TITLE_MODE_OFF
    elif choice and mode == TITLE_MODE_OFF:
        mode = TITLE_MODE_APPEND
    return mode, model


def _progress() -> "runs.ProgressCallback":
    """Return a progress hook that writes each new message once."""
    last: list[str] = []

    def report(info: dict[str, Any]) -> None:
        message = str(info.get("message", ""))
        if message and last != [message]:
            last[:] = [message]
            _say(message)

    return report


@contextmanager
def _stage(message: str) -> Iterator[None]:
    """Say what a long step is doing (the page shows a spinner there)."""
    _say(message)
    yield


def _recording_entry(path: Path, length: float | None) -> dict[str, Any]:
    """Describe one recording of a folder listing."""
    transcript = runs.sibling_transcript(path)
    try:
        stat = path.stat()
        size_mb: float | None = round(stat.st_size / (1024 * 1024), 1)
        saved: str | None = datetime.fromtimestamp(stat.st_mtime).isoformat(
            timespec="seconds"
        )
    except OSError:
        size_mb = saved = None
    return {
        "recording": str(path),
        "saved": saved,
        "size_mb": size_mb,
        "duration_seconds": length,
        "transcript": str(transcript) if transcript.exists() else None,
    }


def _list_folder(folder: Path, count: int | None, only_pending: bool) -> dict[str, Any]:
    """List a folder's recordings, newest first.

    Args:
        folder: The recordings folder.
        count: How many to list at most, or ``None`` for all.
        only_pending: Leave out recordings that have a transcript beside them.

    Returns:
        ``folder`` and ``recordings`` (see :func:`_recording_entry`).
    """
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise CommandError(f"There is no folder {folder}.")
    try:
        found = recordings.list_recordings(folder)
    except OSError as exc:
        raise CommandError(f"{folder} cannot be read: {exc}") from exc
    if only_pending:
        found = [p for p in found if not runs.sibling_transcript(p).exists()]
    if count is not None:
        found = found[: max(0, count)]
    lengths = recordings.durations(found[:RECORDING_PROBE_LIMIT])
    return {
        "folder": str(folder),
        "recordings": [_recording_entry(path, lengths.get(path)) for path in found],
    }


def _transcribe(args: argparse.Namespace) -> int:
    """Run one recording through the app and put the transcript beside it.

    Returns:
        The exit code (see the module docstring).
    """
    plan = _plan(args, to_run=True)
    recording: Path = plan["recording"]
    provider, model = plan["provider"], plan["model"]
    answer = _plan_summary(plan, args.engine)
    if args.srt and provider == PROVIDER_OPENAI and model not in TIMESTAMP_MODELS:
        raise CommandError(
            f"{model} returns no timestamps: for --srt use --model "
            f"{sorted(TIMESTAMP_MODELS)[0]} or --engine local."
        )
    verify = args.verify
    if verify:
        if provider != PROVIDER_OPENAI or model in TIMESTAMP_MODELS:
            raise CommandError(
                "--verify is for OpenAI models without timestamps "
                f"({DEFAULT_MODEL}); the others have exact times already."
            )
        if verify not in LOCAL_MODELS or not _local_installed():
            raise CommandError(
                "--verify needs the local engine (`uv sync --extra local`) and "
                f"one of its models: {', '.join(LOCAL_MODELS)}."
            )
    out_dir = args.out_dir.expanduser().resolve() if args.out_dir else None
    if out_dir is not None and not out_dir.is_dir():
        raise CommandError(f"There is no folder {out_dir}.")
    target = runs.sibling_transcript(recording, out_dir)
    if target.exists() and not args.overwrite:
        _emit(
            {
                **answer,
                "status": "exists",
                "transcript": str(target),
                "message": "This recording already has a transcript; "
                "--overwrite replaces it.",
            }
        )
        return EXIT_NOT_STARTED
    estimate = plan["estimate"]
    paid = provider == PROVIDER_OPENAI or plan["visual"]
    if paid and not args.yes and (estimate is None or estimate > args.max_cost):
        _emit(
            {
                **answer,
                "status": "needs_confirmation",
                "max_cost_usd": args.max_cost,
                "message": "Nothing was sent. The estimate is over the limit"
                if estimate is not None
                else "Nothing was sent. The recording does not say how long it "
                "is, so no estimate can be made",
            }
        )
        return EXIT_NOT_STARTED

    settings = get_settings()
    stem = runs.safe_stem(recording.name)
    work = Path(tempfile.mkdtemp(prefix="cli-", dir=settings.temp_dir))
    results = SimpleNamespace(
        transcript_path=None,
        srt_path=None,
        elapsed_seconds=None,
        cost=None,
        partial=None,
        title=None,
        row_id=None,
        notices=[],
    )
    keep_work = False
    try:
        with checkpoints.active_run():
            if plan["kind"] == "video":
                _say("Extracting audio from video...")
            audio_path, video_path, kind = runs.prepare_source(
                recording, work / f"{stem}.wav"
            )
            request = runs.RunRequest(
                filename=recording.name,
                source_type=kind,
                audio_path=audio_path,
                video_path=video_path,
                transcript_path=work / f"transcript_{stem}.txt",
                srt_path=work / f"transcript_{stem}.srt",
                provider=provider,
                model=model,
                with_timestamps=args.srt,
                visual=plan["visual"],
                span=plan["span"],
                verify=verify,
                batched=args.batched,
                api_key=settings.openai_api_key,
                local_available=_local_installed(),
            )
            title = _title_setting(args.title)
            hooks = runs.RunHooks(
                progress=_progress(),
                stage=_stage,
                load_local_model=runs.load_local_model,
                title_setting=lambda: title,
            )
            runs.run(request, results, hooks)

        cost = results.cost or {}
        answer |= {
            "title": results.title,
            "row_id": results.row_id,
            "elapsed_seconds": results.elapsed_seconds,
            "cost_usd": cost.get("cost_usd"),
            "cost_estimated": cost.get("estimated"),
            "notices": [
                {"level": level, "message": message}
                for level, message in results.notices or []
            ],
        }
        if results.row_id is not None:
            shutil.copyfile(request.transcript_path, target)
            srt_target = None
            if results.srt_path:
                srt_target = target.with_suffix(".srt")
                shutil.copyfile(results.srt_path, srt_target)
            _emit(
                {
                    **answer,
                    "status": "done",
                    "transcript": str(target),
                    "srt": str(srt_target) if srt_target else None,
                }
            )
            return EXIT_DONE
        if results.partial:
            # The partial transcript stays in temp/: beside the recording it
            # would pass for a finished one.
            keep_work = True
            _emit(
                {
                    **answer,
                    "status": "partial",
                    "parts": results.partial,
                    "partial_transcript": str(results.transcript_path),
                    "message": "Run the same command again to transcribe only "
                    "the rest; saved parts are not sent or paid for again.",
                }
            )
            return EXIT_PARTIAL
        errors = [m for level, m in results.notices or [] if level == "error"]
        _emit({**answer, "status": "failed", "message": " ".join(errors) or None})
        return EXIT_FAILED
    finally:
        if keep_work:
            # Only the partial transcript is worth keeping, not the audio.
            for leftover in work.glob("*.wav"):
                with suppress(OSError):
                    leftover.unlink()
        else:
            shutil.rmtree(work, ignore_errors=True)


def _estimate(args: argparse.Namespace) -> int:
    """Say how long a recording is and what the run asked for would cost."""
    plan = _plan(args, to_run=False)
    transcript = runs.sibling_transcript(plan["recording"])
    _emit(
        {
            **_plan_summary(plan, args.engine),
            "status": "estimate",
            "seconds_to_transcribe": plan["seconds"],
            "max_cost_usd": CLI_MAX_COST_USD,
            "transcript": str(transcript) if transcript.exists() else None,
        }
    )
    return EXIT_DONE


def _history(args: argparse.Namespace) -> int:
    """List History entries, newest first, without their text."""
    rows = db.list_transcriptions()
    if args.name:
        needle = args.name.casefold()
        rows = [row for row in rows if needle in row["filename"].casefold()]
    if args.count > 0:
        rows = rows[: args.count]
    _emit(
        {
            "status": "listed",
            "entries": [
                {
                    "row_id": row["id"],
                    "recording": row["filename"],
                    "created_at": row["created_at"],
                    "model": row["model"],
                    "title": row["title"],
                }
                for row in rows
            ],
        }
    )
    return EXIT_DONE


def _is_path(text: str) -> bool:
    """Return True when a command-line argument names a folder, not just a file."""
    return Path(text).parent != Path()


def _rename(args: argparse.Namespace) -> int:
    """Give the History entries of a renamed or moved recording its new name.

    Only the name History shows changes (and the stored audio path, where it
    pointed at the recording itself). The transcript text, title, cost and the
    run's saved parts stay as they are; nothing on disk is touched.

    A live transcript's entry is named after its text file, and is renamed
    the same way from that name to another ``.txt`` name. Given the file's
    new path, the last session's status follows it, so the Live tab still
    shows that session's text.
    """
    old_name, new_name = Path(args.old).name, Path(args.new).name
    if old_name == new_name:
        raise CommandError(f"The old and the new name are the same: {new_name}.")
    # A live transcript has no recording: its entry carries the name of its
    # own text file, and keeps a text file's name.
    old_text, new_text = (
        Path(name).suffix.lower() == ".txt" for name in (old_name, new_name)
    )
    live_entry = old_text and new_text
    if old_text and not new_text:
        raise CommandError(
            f"{old_name} is a live transcript's entry, named after its text "
            "file: its new name ends in .txt too."
        )
    if not live_entry and runs.source_type(Path(new_name)) is None:
        raise CommandError(
            f"{new_name} is not a video or audio file name; give the recording, "
            "not its transcript. (Only a live transcript's entry goes from one "
            ".txt name to another.)"
        )
    new_path: Path | None = None
    if _is_path(args.new):
        new_path = Path(args.new).expanduser().resolve()
        if not new_path.is_file():
            raise CommandError(f"There is no file {new_path}.")
    rows = db.transcriptions_named(old_name)
    if args.ids:
        missing = sorted(set(args.ids) - {row["id"] for row in rows})
        if missing:
            raise CommandError(
                f"History has no entry {', '.join(map(str, missing))} named {old_name}."
            )
        rows = [row for row in rows if row["id"] in set(args.ids)]
    if not rows:
        _emit(
            {
                "status": "not_found",
                "from": old_name,
                "to": new_name,
                "entries": [],
                "message": f"History has no entry named {old_name}.",
            }
        )
        return EXIT_NOT_STARTED
    changes = []
    for row in rows:
        audio_path = row["audio_path"]
        if audio_path and Path(audio_path).name == old_name:
            # An audio file is transcribed where it lies, so the row keeps its
            # path; a video's row points at extracted audio and keeps that.
            audio_path = str(new_path or Path(audio_path).with_name(new_name))
        changes.append((row["id"], new_name, audio_path))
    if not args.dry_run:
        db.rename_transcriptions(changes)
        if live_entry and new_path:
            # The Live tab finds the last session's text through its status.
            live.transcript_moved(old_name, new_path)
        logger.info(
            "Renamed History entries %s: %s -> %s",
            ", ".join(str(row["id"]) for row in rows),
            old_name,
            new_name,
        )
    _emit(
        {
            "status": "dry_run" if args.dry_run else "renamed",
            "from": old_name,
            "to": new_name,
            "entries": [
                {
                    "row_id": row["id"],
                    "created_at": row["created_at"],
                    "title": row["title"],
                }
                for row in rows
            ],
        }
    )
    return EXIT_DONE


def _live_request(args: argparse.Namespace) -> live.LiveRequest:
    """Turn the ``live`` command's options, and the settings, into a request.

    Raises:
        CommandError: If the key is missing, a language code is not one the
            live model takes, the quiet minutes are below zero, or the
            transcript file already exists.
    """
    settings = get_settings()
    # The second one is the key typed into the page, handed to the session
    # the page starts (see Settings.live_api_key).
    api_key = settings.openai_api_key or settings.live_api_key
    if not api_key:
        raise CommandError(
            "No OpenAI API key: set OPENAI_API_KEY in the app's .env file."
        )
    if args.any_language and args.languages:
        raise CommandError("Give --language or --any-language, not both.")
    if args.no_keywords and args.keywords:
        raise CommandError("Give --keyword or --no-keywords, not both.")
    if args.stop_after_quiet is not None and not args.stop_after_quiet >= 0:
        raise CommandError("--stop-after-quiet takes minutes, 0 or more (0: never).")
    pause = args.paragraph_pause
    if pause is not None and live.paragraph_pause(pause) is None:
        raise CommandError(
            f"--paragraph-pause takes seconds, {LIVE_PARAGRAPH_PAUSE_MIN:g} to "
            f"{LIVE_PARAGRAPH_PAUSE_MAX:g}."
        )
    if args.title and args.no_history:
        raise CommandError(
            "--title names the session's History entry; --no-history makes none."
        )
    chosen = live.chosen_settings()
    languages = [code.strip().lower() for code in args.languages or []]
    if not languages and not args.any_language:
        languages = list(chosen.languages)
    keywords = args.keywords or []
    if not keywords and not args.no_keywords:
        keywords = list(chosen.keywords)
    unknown = [code for code in languages if code not in LIVE_LANGUAGES]
    if unknown:
        raise CommandError(
            f"The live model does not take the language {', '.join(unknown)}. "
            f"It takes: {', '.join(LIVE_LANGUAGES)}."
        )
    transcript = (
        args.out.expanduser().resolve() if args.out else live.default_transcript_path()
    )
    if transcript.exists():
        raise CommandError(f"{transcript} already exists; give another --out.")
    recording = _existing_recording(args.from_file) if args.from_file else None
    return live.LiveRequest(
        api_key=api_key,
        source=LIVE_SOURCE_FILE if recording else LIVE_SOURCE_CAPTURE,
        transcript=transcript,
        recording=recording,
        languages=tuple(languages),
        keywords=tuple(keywords),
        prompt=settings.live_prompt if args.prompt is None else args.prompt,
        delay=args.delay or chosen.delay,
        microphone=not args.no_microphone,
        max_minutes=max(0.0, args.max_minutes),
        who=chosen.who if args.who is None else args.who,
        quiet_stop_minutes=(
            chosen.quiet_stop_minutes
            if args.stop_after_quiet is None
            else args.stop_after_quiet
        ),
        paragraph_pause=chosen.paragraph_pause if pause is None else pause,
    )


def _live_arguments(args: argparse.Namespace) -> list[str]:
    """Say the ``live`` command's options again, for the process of ``--detach``.

    Built from what was understood, not from what was typed: each option is
    one ``--option=value`` item (a term that starts with "-" is not read as
    an option), paths are made whole (that process runs in the app's folder),
    and ``--detach`` itself cannot come through, however it was shortened.

    Returns:
        The options of the session to start, ``--quiet`` first: nobody reads
        its standard error, and the paragraphs are in the transcript file.
    """
    said = ["--quiet"]
    said += [f"--language={code}" for code in args.languages or []]
    said += [f"--keyword={term}" for term in args.keywords or []]
    switches = {
        "--any-language": args.any_language,
        "--no-keywords": args.no_keywords,
        "--no-microphone": args.no_microphone,
        "--no-history": args.no_history,
    }
    said += [name for name, given in switches.items() if given]
    if args.prompt is not None:
        said.append(f"--prompt={args.prompt}")
    if args.delay:
        said.append(f"--delay={args.delay}")
    choices = (("who", args.who), ("window", args.window), ("title", args.title))
    for name, choice in choices:
        if choice is not None:
            said.append(f"--{name}" if choice else f"--no-{name}")
    if args.from_file:
        said.append(f"--from-file={args.from_file.expanduser().resolve()}")
    if args.out:
        said.append(f"--out={args.out.expanduser().resolve()}")
    said.append(f"--max-minutes={args.max_minutes:g}")
    if args.stop_after_quiet is not None:
        said.append(f"--stop-after-quiet={args.stop_after_quiet:g}")
    if args.paragraph_pause is not None:
        said.append(f"--paragraph-pause={args.paragraph_pause:g}")
    return said


def _live_answer(status: dict[str, Any]) -> dict[str, Any]:
    """Word a session's last status as the answer its own command would give.

    For ``live --wait`` after a session that left no answer of its own: one
    that runs in a terminal (which got the answer), or one that was ended
    from outside.
    """
    over = status.get("state") in (
        live.STATE_DONE,
        live.STATE_STOPPED,
        live.STATE_FAILED,
    )
    # Its transcript is in History under the file's name, if it got that far.
    name = Path(status.get("transcript") or "").name
    rows = db.transcriptions_named(name) if name else []
    return {
        "status": status.get("state") if over else live.STATE_FAILED,
        "transcript": status.get("transcript") or None,
        "source": status.get("source"),
        "model": status.get("model"),
        "languages": status.get("languages"),
        "delay": status.get("delay"),
        "who": status.get("who"),
        "paragraph_pause": status.get("paragraph_pause"),
        "started_at": status.get("started_at"),
        "seconds": status.get("seconds"),
        "seconds_sent": status.get("seconds_sent"),
        "paragraphs": status.get("paragraphs"),
        "cost_usd": status.get("cost_usd"),
        "cost_estimated": True,
        "row_id": rows[0]["id"] if rows else None,
        "title": rows[0]["title"] if rows else None,
        "notices": [],
        "message": (
            status.get("message") or None
            if over
            else "The session ended without saying how: its process was closed "
            "from outside. The text up to there is in its transcript file."
        ),
    }


def _live_title(
    row_id: int | None, choice: bool | None, api_key: str
) -> tuple[str | None, list[dict[str, str]]]:
    """Name a finished live transcript when the AI title setting asks for it.

    After the session's History row, which is what gets the title: the same
    request, cost and row as the button in History. A title that cannot be
    made costs the session only a notice; its transcript is saved either way.

    Args:
        row_id: The session's History row; ``None`` when it made none.
        choice: ``--title`` (True), ``--no-title`` (False) or neither (the
            setting chosen on the page).
        api_key: OpenAI API key.

    Returns:
        The title (``None`` without one) and the notices for the answer.
    """
    mode, model = _title_setting(choice)
    if row_id is None or mode == TITLE_MODE_OFF:
        return None, []
    _say("Writing a title…")
    title, problem = titles.title_saved(row_id, api_key, model)
    if problem:
        logger.warning("No AI title for the live transcript: %s", problem)
        return None, [{"level": "warning", "message": f"No AI title: {problem}"}]
    return title, []


def _live_wait(args: argparse.Namespace) -> int:
    """Return when the running session has ended, with its result.

    With ``--stop`` the session is asked to finish first. What a session
    started apart answered at its end is passed on as it is; for any other
    the answer is made from its last status.
    """
    if args.stop and not live.request_stop():
        _emit({"status": "not_running", "message": "No live transcript is running."})
        return EXIT_NOT_STARTED
    try:
        live.wait_until_over()
    except KeyboardInterrupt:
        _emit(
            {
                "status": "running",
                "session": live.read_status(),
                "message": "No longer waiting; the session goes on.",
            }
        )
        return EXIT_PARTIAL
    status = live.read_status()
    if status is None:
        _emit(
            {
                "status": "idle",
                "session": None,
                "message": "No live transcript has run on this computer.",
            }
        )
        return EXIT_NOT_STARTED
    answer = live.read_answer(wait=LIVE_ANSWER_WAIT_SECONDS) or _live_answer(status)
    _emit(answer)
    return EXIT_FAILED if answer.get("status") == live.STATE_FAILED else EXIT_DONE


def _live(args: argparse.Namespace) -> int:
    """Run a live transcript, or ask about, wait for or stop the one that is running."""
    single = ("status", "check", "detach", "pause", "resume")
    alone = [name for name in single if getattr(args, name)]
    if args.mark is not None:
        alone.append("mark")
    change = args.change_paragraph_pause
    if change is not None:
        alone.append("change-paragraph-pause")
    if len(alone) > 1 or (alone and (args.stop or args.wait)):
        raise CommandError(
            "Give one of --status, --check, --detach, --pause, --resume, --mark "
            "and --change-paragraph-pause, or --stop, --wait or both of those."
        )
    if change is not None:
        if live.paragraph_pause(change) is None:
            raise CommandError(
                "--change-paragraph-pause takes seconds, "
                f"{LIVE_PARAGRAPH_PAUSE_MIN:g} to {LIVE_PARAGRAPH_PAUSE_MAX:g}."
            )
        obeyed = live.set_paragraph_pause(change)
        if obeyed is None:
            _emit(
                {"status": "not_running", "message": "No live transcript is running."}
            )
            return EXIT_NOT_STARTED
        _emit(
            {
                "status": "changed",
                "paragraph_pause": change,
                "session": live.read_status(),
                "message": None
                if obeyed
                else "The session has not said so yet; `live --status` will.",
            }
        )
        return EXIT_DONE
    if args.pause or args.resume:
        obeyed = live.set_paused(args.pause)
        if obeyed is None:
            _emit(
                {"status": "not_running", "message": "No live transcript is running."}
            )
            return EXIT_NOT_STARTED
        _emit(
            {
                "status": "paused" if args.pause else "resumed",
                "session": live.read_status(),
                "message": None
                if obeyed
                else "The session has not said so yet; `live --status` will.",
            }
        )
        return EXIT_DONE
    if args.mark is not None:
        if not live.request_mark(args.mark):
            _emit(
                {"status": "not_running", "message": "No live transcript is running."}
            )
            return EXIT_NOT_STARTED
        _emit({"status": "marked", "session": live.read_status()})
        return EXIT_DONE
    if args.check:
        # Also while a session runs: Windows lets several listen at once. How
        # it stands meanwhile, and its answer, also go where the page reads
        # them: "Test the sound" shows the levels while this listens.
        try:
            heard = live.check_sound(
                microphone=not args.no_microphone, on_progress=live.write_check
            )
        except AppError as exc:
            live.write_check({"status": live.STATE_FAILED, "message": str(exc)}, True)
            raise
        answer = {"status": "checked", "session_running": live.is_running(), **heard}
        live.write_check(answer, sure=True)
        _emit(answer)
        return EXIT_DONE
    if args.wait:
        return _live_wait(args)
    if args.status:
        _emit(
            {
                "status": "running" if live.is_running() else "idle",
                "session": live.read_status(),
            }
        )
        return EXIT_DONE
    if args.stop:
        if not live.request_stop():
            _emit(
                {"status": "not_running", "message": "No live transcript is running."}
            )
            return EXIT_NOT_STARTED
        _emit({"status": "stop_requested", "session": live.read_status()})
        return EXIT_DONE
    if live.is_running():
        _emit(
            {
                "status": "already_running",
                "session": live.read_status(),
                "message": "A live transcript is already running on this computer; "
                "stop it first with `live --stop`.",
            }
        )
        return EXIT_NOT_STARTED
    request = _live_request(args)
    if args.detach:
        # What the request above refuses is refused here, in this terminal;
        # the session itself reads its options again in its own process.
        problem = live.start_detached(_live_arguments(args))
        if problem:
            _emit({"status": "failed", "message": problem})
            return EXIT_FAILED
        _emit(
            {
                "status": "started",
                "session": live.read_status(),
                "message": "The session runs as a process of its own: `live "
                "--status` shows it, `live --stop` ends it, and `live --wait` "
                "returns when it has ended, with its result.",
            }
        )
        return EXIT_DONE
    if live.chosen_settings().window if args.window is None else args.window:
        live_window.start()
    stop = threading.Event()
    # Ctrl+C (and Ctrl+Break, which is what one process can send another on
    # Windows) ends the session the same way --stop does: the open turn is
    # finished and the result is still written.
    handled = [signal.SIGINT, getattr(signal, "SIGBREAK", signal.SIGTERM)]
    previous = {
        number: signal.signal(number, lambda *_: stop.set()) for number in handled
    }
    what = (
        f"Playing {request.recording.name}"
        if request.recording
        else "Listening to this computer's sound"
    )
    _say(f"{what}; the text goes to {request.transcript}")
    try:
        result = live.run(request, stop=stop, on_paragraph=None if args.quiet else _say)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    row_id = None if args.no_history else live.save_to_history(result)
    # After the session's lock is free: `live --wait` waits for this answer
    # (LIVE_ANSWER_WAIT_SECONDS), the page and the small window do not.
    title, notices = _live_title(row_id, args.title, request.api_key)
    _emit(
        {
            "status": result.state,
            "transcript": result.transcript or None,
            "source": result.source,
            "model": LIVE_MODEL,
            "languages": list(request.languages),
            "delay": request.delay,
            "who": request.who,
            # What it ended with: the pause can be changed while it runs.
            "paragraph_pause": result.paragraph_pause or request.paragraph_pause,
            "started_at": result.started_at,
            "seconds": result.seconds,
            "seconds_sent": result.seconds_sent,
            "paragraphs": result.paragraphs,
            "cost_usd": result.cost_usd,
            "cost_estimated": True,
            "row_id": row_id,
            "title": title,
            "notices": notices,
            "message": result.message or None,
        }
    )
    return EXIT_FAILED if result.state == live.STATE_FAILED else EXIT_DONE


def main(argv: list[str] | None = None) -> int:
    """Run one command.

    Args:
        argv: The arguments, without the program name (default: the process's).

    Returns:
        The exit code (see the module docstring).
    """
    for stream in (sys.stdout, sys.stderr):
        # A pipe on Windows gets the ANSI code page, which cannot write "š".
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    try:
        if args.command == "latest":
            _emit({"status": "listed", **_list_folder(args.folder, args.count, False)})
            return EXIT_DONE
        if args.command == "pending":
            _emit({"status": "listed", **_list_folder(args.folder, None, True)})
            return EXIT_DONE
        if args.command == "estimate":
            return _estimate(args)
        enable_file_log()
        db.init_db()
        if args.command == "live":
            return _live(args)
        if args.command == "history":
            return _history(args)
        if args.command == "rename":
            return _rename(args)
        return _transcribe(args)
    except AppError as exc:
        _emit({"status": "failed", "message": str(exc)})
        return EXIT_FAILED
    except Exception as exc:
        # Whatever went wrong, the caller reads JSON, not a traceback.
        logger.exception("Command failed")
        _emit({"status": "failed", "message": f"Unexpected error: {exc}"})
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
