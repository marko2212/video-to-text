"""Streamlit UI for the video & audio transcription app.

This module is presentation-only: audio preparation lives in :mod:`audio`, the
transcription pipeline in :mod:`transcribe`, configuration in :mod:`config`, and
history persistence in :mod:`db`.

Clicking Start only records a job (in the button's callback); the run that
follows draws every control disabled and then does the work at the end of the
script. Streamlit stops a running script whenever a widget changes, so while a
job runs nothing that could change is left clickable — except Stop, which uses
exactly that — and History lives in a fragment, whose reruns wait for the job
instead of cancelling it. A job records the thread doing it, because a stopped
script keeps running until its next Streamlit call — possibly a minute later,
after a paid request returns.

Several uploads at once are a queue, taken one at a time: the page works on the
first not yet transcribed, and the job that finished it requests the next one's
job before rerunning — so each file gets a locked page, a run and a History row
of its own, with the settings drawn once.
"""

import importlib.util
import json
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import time as clock_time
from datetime import timedelta
from math import ceil
from pathlib import Path
from typing import Any, ClassVar

import streamlit as st

import ask
import audio
import checkpoints
import db
import frames
import hotkey
import live
import live_window
import recordings
import runs
import titles
import transcribe
import usage
import vision
import waveform
from config import (
    ANSWER_MODELS,
    APP_ICON_PATH,
    AUDIO_FORMATS,
    BROWSER_UNPLAYABLE_AUDIO,
    CHECKPOINT_MAX_AGE_DAYS,
    DEFAULT_FRAME_DETAIL,
    DEFAULT_LIVE_DELAY,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_TITLE_MODEL,
    DEFAULT_VERIFY_MODEL,
    FRAME_DETAIL_LEVELS,
    FRAME_INTERVAL_MAX_SECONDS,
    FRAME_INTERVAL_MIN_SECONDS,
    FRAME_INTERVAL_STEP_SECONDS,
    FRAME_MAX_INTERVAL_SECONDS,
    FRAME_MIN_INTERVAL_SECONDS,
    HISTORY_OLDEST_FIRST,
    HISTORY_ORDERS,
    JOB_WATCHDOG_SECONDS,
    LIVE_CHECK_REFRESH_SECONDS,
    LIVE_CHECK_SECONDS,
    LIVE_DELAYS,
    LIVE_LANGUAGES,
    LIVE_MAX_MINUTES,
    LIVE_PAGE_REFRESH_SECONDS,
    LIVE_PAGE_TEXT_HEIGHT,
    LIVE_PARAGRAPH_PAUSE_MAX,
    LIVE_PARAGRAPH_PAUSE_MIN,
    LIVE_PARAGRAPH_PAUSE_STEP,
    LIVE_PARAGRAPH_SOFT_SECONDS,
    LIVE_PRICE_PER_MINUTE,
    LOCAL_BATCH_SIZE,
    LOCAL_MODEL_SIZES_MB,
    LOCAL_MODELS,
    PREFERENCE_OFF,
    PREFERENCE_ON,
    PREFERENCE_SERBIAN_LATIN,
    PREVIEW_ABOVE_MB,
    PROVIDER_LOCAL,
    PROVIDER_OPENAI,
    PROVIDERS,
    RECORDING_PROBE_LIMIT,
    REMAINING_PATTERN,
    REMAINING_ROUND_SECONDS,
    SCRATCH_MAX_AGE_HOURS,
    SOURCE_FOLDER,
    SOURCE_UPLOAD,
    SOURCES,
    TIMESTAMP_MODELS,
    TITLE_MODE_OFF,
    TITLE_MODELS,
    TITLE_MODES,
    TITLE_REPEAT_GUARD_SECONDS,
    TRANSCRIPTION_MODEL_NOTES,
    TRANSCRIPTION_MODELS,
    TRIM_CLOCK_LIMIT_SECONDS,
    TRIM_STEP_SECONDS,
    VIDEO_FORMATS,
    VISION_MODELS,
    WORKING_COPY_MAX_AGE_HOURS,
    get_settings,
    split_list,
)
from exceptions import AppError
from logger import enable_file_log, get_logger

logger = get_logger(__name__)

# Phrasing and naming shared with the command line live in runs.py.
_describe_cost = runs.describe_cost
_describe_verified = runs.describe_verified
_format_length = runs.format_length
_safe_stem = runs.safe_stem

# faster-whisper is an optional dependency (install via `uv sync --extra local`).
LOCAL_AVAILABLE = importlib.util.find_spec("faster_whisper") is not None

# Session-state keys describing one upload and its result. Listed once because
# they are initialised, reset on a new upload, and cleared on cleanup — three
# hand-kept copies drifted apart and left new keys uninitialised.
_RUN_STATE_KEYS = (
    "audio_path",
    "video_path",
    "preview_path",
    "transcript_path",
    "srt_path",
    "elapsed_seconds",
    "run_cost",
    "partial",
    "run_notices",
    "run_title",
    "run_row_id",
)
# Keys that live alongside the run state but are not reset by a new upload:
# ``upload_id`` is what detects a new file (an upload's id, or a folder file's
# path) and ``source_version`` the folder file's size and time when it was
# chosen; ``job`` is the run request, and ``uploader_generation`` is bumped to
# empty the uploader after a cleanup. Several uploads at once are a queue:
# ``queue_done`` holds the ids of those transcribed and saved in this session,
# ``queue_waiting`` the names of those after the one the page works on, and
# ``queue_finished`` the names a running queue has got through since Start.
_QUEUE_KEYS = ("queue_done", "queue_waiting", "queue_finished", "queue_place")
_SESSION_KEYS = (
    *_RUN_STATE_KEYS,
    *_QUEUE_KEYS,
    "original_filename",
    "upload_id",
    "source_version",
    "job",
    "uploader_generation",
    "delete_asked",
    "clean_asked",
)
# The Live tab's widgets whose values are kept while they are not drawn (the
# start form while a session runs, and through the reruns of Start and Stop).
# The microphone's box and the pause are in the Settings box, which is drawn
# in every run; they are kept here too, as before, should a run stop short.
_LIVE_WIDGET_KEYS = (
    "live_microphone",
    "live_answer_model",
    "live_pause_box",
)

ProgressCallback = Callable[[dict[str, Any]], None]


@st.cache_resource(show_spinner=False)
def _live_window_with_the_app() -> bool:
    """Open the small window as the app starts: once, however many tabs open.

    Returns:
        Whether it was opened, or asked back (see
        :func:`live_window.with_the_app`).
    """
    return live_window.with_the_app()


@st.cache_resource(show_spinner=False)
def load_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    """Load and cache a local faster-whisper model (downloads on first use).

    Args:
        model_name: Model size (e.g. ``"base"``).
        device: Compute device ("auto", "cpu" or "cuda").
        compute_type: Quantization (e.g. ``"int8"``).

    Returns:
        A loaded ``faster_whisper.WhisperModel`` instance.
    """
    return runs.load_whisper_model(model_name, device, compute_type)


def _model_is_cached(model_name: str) -> bool:
    """Return True if the local model is already downloaded on disk."""
    from faster_whisper import download_model

    try:
        download_model(
            model_name,
            cache_dir=str(get_settings().whisper_model_dir),
            local_files_only=True,
        )
        return True
    except Exception:
        return False


@st.cache_data(show_spinner=False)
def _cached_digest(path: str, size: int, mtime_ns: int) -> str:
    """Hash a file once; size and mtime are part of the key so edits re-hash.

    Args:
        path: File path.
        size: File size in bytes (cache key only).
        mtime_ns: Modification time (cache key only).

    Returns:
        The file's :func:`checkpoints.file_digest`.
    """
    del size, mtime_ns  # cache key only
    return checkpoints.file_digest(Path(path))


def _digest(path: Path) -> str:
    """Return a file's content digest, hashing it only the first time.

    Args:
        path: File to identify.

    Returns:
        The digest used to name checkpoint directories.
    """
    stat = path.stat()
    return _cached_digest(str(path), stat.st_size, stat.st_mtime_ns)


def _digest_if_any(path: Path | None) -> str | None:
    """Return a file's digest, or ``None`` when there is no readable file.

    Args:
        path: File to identify, if any.

    Returns:
        :func:`_digest` of the file, or ``None``.
    """
    try:
        return _digest(path) if path else None
    except OSError:
        return None


def resolve_openai_key() -> str | None:
    """Return the OpenAI key from settings (.env) or the Settings tab's field, if any.

    Returns:
        The API key string, or ``None`` if none has been provided.
    """
    return get_settings().openai_api_key or st.session_state.get("openai_api_key_ui")


def render_settings_tab(disabled: bool) -> Any:
    """Render the Settings tab: what is chosen once and kept from then on.

    A tab of its own, the last one, instead of a sidebar (the owner,
    2026-12-06): the sidebar had grown crowded, half of it was folded away,
    and it took a fifth of the page from every other tab. Here everything
    stands in the open, in two columns. A change is saved as it is made.
    What holds for the whole app is here; the live transcript's settings
    are in the Live tab's own Settings box (since the evening of that day).

    Args:
        disabled: True while a job runs, so a change cannot stop it.

    Returns:
        The box for the working files, which is filled at the end of the
        run (:func:`render_working_files`).
    """
    st.subheader(":material/settings: Settings")
    st.caption(
        "Kept on this computer and used from the next transcript on; each "
        "change is saved as it is made."
    )
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            render_key_setting(disabled)
        with st.container(border=True):
            render_title_settings(disabled)
    with right:
        with st.container(border=True):
            render_script_settings(disabled)
        return st.container(border=True)


def render_key_setting(disabled: bool) -> None:
    """Say where the OpenAI key comes from; offer a field when ``.env`` has none.

    Args:
        disabled: True while a job runs, so editing the key cannot stop it.
    """
    if get_settings().openai_api_key:
        # One small line, not a green box: it is the usual state (the owner,
        # 2026-12-05).
        st.markdown("**:material/key: OpenAI API key**")
        st.caption("Loaded from `.env`.")
        return
    st.text_input(
        "OpenAI API key",
        type="password",
        key="openai_api_key_ui",
        placeholder="sk-...",
        disabled=disabled,
        help=(
            "Needed only for the OpenAI API provider. Stored only for "
            "this session — never written to disk. Set `OPENAI_API_KEY` "
            "in a `.env` file to load it automatically every run."
        ),
    )


def _format_size(size: int) -> str:
    """Render a number of bytes as ``1.2 GB`` or ``340.5 MB``.

    Args:
        size: Bytes.

    Returns:
        The size, in GB from 1 GB up.
    """
    megabytes = size / (1024 * 1024)
    if megabytes >= 1024:
        return f"{megabytes / 1024:.1f} GB"
    if megabytes >= 0.1:
        return f"{megabytes:.1f} MB"
    return "under 0.1 MB"


def render_working_files(disabled: bool) -> None:
    """Say how much space the working files take, and offer to delete them now.

    On the Settings tab, apart from the steps of a transcription: copies a
    day old go by themselves when the page is opened, so the button is rarely
    needed, and it also deletes saved parts of unfinished runs — nothing to
    have next to Start. Drawn after the page, so the size includes what this
    run prepared (an extracted WAV).

    Args:
        disabled: True while a job runs.
    """
    st.markdown("**:material/cleaning_services: Working files**")
    size = checkpoints.working_files_size()
    st.caption(f"**{_format_size(size)}** in use." if size else "Nothing to clean.")
    # A live transcript keeps its lock and status in temp/ as well.
    locked = disabled or checkpoints.any_active_run() or live.is_running()
    if st.session_state.clean_asked:
        st.warning(
            "Delete all working files now? Saved parts of unfinished runs go too, "
            "so such a run would start again from the beginning. History stays.",
            icon=":material/delete_sweep:",
        )
        # Cancel first, where the button was: a double click lands on it.
        with st.container(horizontal=True):
            st.button(
                "Cancel",
                key="keep_temp",
                on_click=_set_asked,
                args=("clean_asked", None),
            )
            st.button(
                "Yes, clean up",
                key="clean_temp_yes",
                disabled=locked,
                on_click=clean_temp_files,
            )
    else:
        st.button(
            "Clean temporary files",
            key="clean_temp",
            disabled=locked,
            on_click=_set_asked,
            args=("clean_asked", True),
            help=(
                "Deletes everything in `temp/` and `uploads/` now: uploads, "
                "extracted audio, transcripts and saved parts of unfinished runs. "
                "History is kept. Asks once before it deletes. Uploads and "
                "extracted audio older than a day are deleted anyway when the "
                "page is opened. Unavailable while a transcription or a live "
                "transcript runs."
            ),
        )
    message = st.session_state.get("clean_message")
    if message:
        getattr(st, message[0])(message[1])
        st.session_state.clean_message = None


def _set_asked(key: str, value: Any) -> None:
    """Open or close a "delete for good?" question (a button callback).

    Args:
        key: ``clean_asked`` or ``delete_asked``.
        value: What is asked about (True, or a History row's id), or ``None``
            to close the question.
    """
    st.session_state[key] = value


# Choices kept across sessions: session-state key (also the widget's key and
# the stored name) → (offered values, or None for free text; default).
_PREFERENCES: dict[str, tuple[list[str] | None, str]] = {
    "title_mode": (list(TITLE_MODES), TITLE_MODE_OFF),
    "title_model": (TITLE_MODELS, DEFAULT_TITLE_MODEL),
    "source": (list(SOURCES), SOURCE_UPLOAD),
    "recordings_folder": (None, ""),
    # What every live transcript starts with (the Live tab's Settings box).
    # Until one is chosen there it is what `.env` says (the caller gives that
    # as the default). The command line reads the same
    # (`live.chosen_settings`).
    live.PREFERENCE_LANGUAGES: (None, ""),
    live.PREFERENCE_KEYWORDS: (None, ""),
    live.PREFERENCE_DELAY: (list(LIVE_DELAYS), DEFAULT_LIVE_DELAY),
    live.PREFERENCE_WHO: ([live.WHO_ON, live.WHO_OFF], live.WHO_ON),
}


def _preference(key: str, default: str | None = None) -> str:
    """Return a kept choice, loading the stored one when the session has none.

    Args:
        key: A key of ``_PREFERENCES``.
        default: What to take when nothing is stored, instead of the key's
            usual default (a value that comes from the settings).

    Returns:
        The value in session state; a stored value no longer offered (a model
        since removed) falls back to the default.
    """
    options, usual = _PREFERENCES[key]
    value = st.session_state.get(key)
    if not isinstance(value, str) or (options is not None and value not in options):
        value = db.get_preferences().get(key)
        if value is None or (options is not None and value not in options):
            value = usual if default is None else default
        st.session_state[key] = value
    return value


def _title_preferences() -> tuple[str, str]:
    """Return the AI title mode and model, loading the stored ones once a session.

    Returns:
        The mode (a ``TITLE_MODES`` key) and the chat model.
    """
    return _preference("title_mode"), _preference("title_model")


def _save_preference(key: str) -> None:
    """Store a Settings choice as soon as it changes (a widget callback).

    Args:
        key: The widget's session-state key, also the preference name.
    """
    db.set_preference(key, st.session_state[key])


def _save_serbian_latin() -> None:
    """Store whether Serbian is written in Latin script (a widget callback)."""
    value = PREFERENCE_ON if st.session_state.serbian_latin_box else PREFERENCE_OFF
    db.set_preference(PREFERENCE_SERBIAN_LATIN, value)


def render_script_settings(disabled: bool) -> None:
    """Offer to write Serbian in Latin script; kept across sessions.

    What ``SERBIAN_LATIN`` in ``.env`` says holds until it is chosen here (the
    owner, 2026-12-06: a live transcript of one speaker came out partly in
    Cyrillic and partly in Latin, and the switch was in ``.env`` only).

    Args:
        disabled: True while a job runs, so a change cannot stop it.
    """
    st.markdown("**:material/translate: Serbian script**")
    st.session_state.setdefault(
        "serbian_latin_box",
        db.preference_on(PREFERENCE_SERBIAN_LATIN, get_settings().serbian_latin),
    )
    st.checkbox(
        "Write Serbian in Latin script",
        key="serbian_latin_box",
        on_change=_save_serbian_latin,
        disabled=disabled,
        help=(
            "The models choose the script themselves, so one meeting can come "
            "out partly in Cyrillic and partly in Latin. On, Serbian Cyrillic "
            "is rewritten in Latin in every transcript made from now on, "
            "recorded or live. Macedonian shares the letters Serbian is "
            "recognised by and is rewritten too: leave this off if your "
            "meetings are also in Macedonian and it should stay in Cyrillic. "
            "Russian and Bulgarian are left alone."
        ),
    )


def render_title_settings(disabled: bool) -> None:
    """Offer the AI title mode and model; both are kept across sessions.

    The model is drawn only while titles are on: off, there is nothing to
    choose (the owner, 2026-12-05: "Settings is getting crowded").

    Args:
        disabled: True while a job runs, so a change cannot stop it.
    """
    _, model = _title_preferences()
    st.markdown("**:material/label: AI title**")
    mode = st.radio(
        "Name each transcript from its content",
        options=list(TITLE_MODES),
        format_func=TITLE_MODES.get,
        key="title_mode",
        on_change=_save_preference,
        args=("title_mode",),
        disabled=disabled,
        help=(
            "After each run a chat model reads the transcript and writes a short "
            "title; a live transcript gets its title when it is stopped. "
            "**Replace** shows the title instead of the file name; **Add** "
            "shows `file name - title`. Used in History and for downloaded files; "
            "the original file name is kept, so changing this applies to earlier "
            "transcripts too."
        ),
    )
    if mode == TITLE_MODE_OFF:
        # A widget that is not drawn loses its state: assigning the key to
        # itself keeps the chosen model in the session meanwhile (the button
        # in History uses it also while titles are off).
        st.session_state.title_model = model
        return
    model = st.selectbox(
        "Title model",
        options=TITLE_MODELS,
        key="title_model",
        on_change=_save_preference,
        args=("title_model",),
        disabled=disabled,
        help=(
            "Uses your OpenAI key, after OpenAI and Local runs and after live "
            "transcripts alike."
        ),
    )
    per_hour = titles.estimate_cost_per_hour(model)
    if per_hour:
        st.caption(
            f"About {usage.format_usd(per_hour)} per hour of recording, added to "
            "the run's cost."
        )
    if not resolve_openai_key():
        st.warning("An AI title needs an OpenAI API key.")


def _language_codes(typed: str) -> tuple[list[str], list[str]]:
    """Read what was typed as the languages of a live transcript.

    Capitals, spaces and semicolons are a way of typing, not a mistake.

    Args:
        typed: Language codes separated by commas.

    Returns:
        The codes, and those among them the live model does not take.
    """
    codes = [code.lower() for code in split_list(typed.replace(";", ","))]
    return codes, [code for code in codes if code not in LIVE_LANGUAGES]


def _live_settings() -> tuple[str, str, bool]:
    """Return what every live transcript starts with, loading the stored choice.

    Kept across sessions like the AI title's settings. Until something is
    chosen on the Settings tab they are what ``.env`` says, and without that
    the app's own defaults.

    Returns:
        The languages as typed (codes separated by commas; empty for any
        language), the model's delay, and whether each paragraph is marked
        with who spoke.
    """
    settings = get_settings()
    languages = _preference(
        live.PREFERENCE_LANGUAGES, ", ".join(split_list(settings.live_languages))
    )
    delay = _preference(live.PREFERENCE_DELAY, settings.live_delay)
    who = _preference(
        live.PREFERENCE_WHO, live.WHO_ON if settings.live_who else live.WHO_OFF
    )
    return languages, delay, who == live.WHO_ON


def _save_live_languages() -> None:
    """Store the languages typed into Settings (a widget callback).

    A code the live model does not take is not stored: the field keeps what
    was typed and the tab says what is wrong with it.
    """
    codes, unknown = _language_codes(st.session_state[live.PREFERENCE_LANGUAGES])
    if unknown:
        return
    tidy = ", ".join(codes)
    st.session_state[live.PREFERENCE_LANGUAGES] = tidy
    db.set_preference(live.PREFERENCE_LANGUAGES, tidy)


def _save_live_keywords() -> None:
    """Store the names and terms typed into Settings (a widget callback).

    The field then shows them as they are kept: commas between them, each
    once. Emptied, it is kept empty: no names, whatever ``.env`` gives.
    """
    typed = st.session_state[live.PREFERENCE_KEYWORDS]
    tidy = ", ".join(live.typed_keywords(typed))
    st.session_state[live.PREFERENCE_KEYWORDS] = tidy
    db.set_preference(live.PREFERENCE_KEYWORDS, tidy)


def _save_live_who() -> None:
    """Store whether live transcripts say who spoke (a widget callback)."""
    value = live.WHO_ON if st.session_state.live_who_box else live.WHO_OFF
    st.session_state[live.PREFERENCE_WHO] = value
    db.set_preference(live.PREFERENCE_WHO, value)


def _save_live_quiet_stop() -> None:
    """Store after how many quiet minutes a live transcript ends (a widget callback)."""
    minutes = st.session_state.live_quiet_box
    db.set_preference(live.PREFERENCE_QUIET_STOP, f"{minutes:g}")


def _save_live_window() -> None:
    """Store whether the small window is shown while it listens (a widget callback)."""
    value = live.WINDOW_ON if st.session_state.live_window_box else live.WINDOW_OFF
    db.set_preference(live.PREFERENCE_WINDOW, value)


def _save_live_window_stay() -> None:
    """Store whether the small window comes up with the app (a widget callback).

    Switched on, the window is opened at once: the app has started already.
    """
    box = st.session_state.live_window_stay_box
    db.set_preference(
        live.PREFERENCE_WINDOW_STAY, live.WINDOW_ON if box else live.WINDOW_OFF
    )
    if box:
        st.session_state.live_window_failed = not live_window.stand()


def _save_live_window_mark() -> None:
    """Store whether the small window has a Mark button (a widget callback)."""
    box = st.session_state.live_window_mark_box
    db.set_preference(
        live.PREFERENCE_WINDOW_MARK, live.WINDOW_ON if box else live.WINDOW_OFF
    )


def _save_live_window_private() -> None:
    """Store whether the small window is left out of captures (a widget callback).

    A window that is already on the screen takes it at its next look.
    """
    box = st.session_state.live_window_private_box
    db.set_preference(
        live.PREFERENCE_WINDOW_PRIVATE, live.WINDOW_ON if box else live.WINDOW_OFF
    )


def _save_live_window_hotkey() -> None:
    """Store the shortcut that hides and shows the small window (a widget callback).

    Emptied, there is none. What is no shortcut is not stored: the field
    keeps what was typed and the box says what is wrong with it.
    """
    typed = st.session_state.live_window_hotkey_box.strip()
    read = hotkey.parse(typed)
    if typed and read is None:
        return
    tidy = read.text if read else ""
    st.session_state.live_window_hotkey_box = tidy
    db.set_preference(live.PREFERENCE_WINDOW_HOTKEY, tidy)


def _save_live_paragraph_pause() -> None:
    """Store the pause that ends a live transcript's paragraph (a widget callback).

    A session that is running takes it too, from its next look on: this is
    the one setting that is tuned while one listens (sentences that come out
    as paragraphs of their own are seen only then).
    """
    seconds = st.session_state.live_pause_box
    db.set_preference(live.PREFERENCE_PARAGRAPH_PAUSE, f"{seconds:g}")
    live.request_paragraph_pause(seconds)


def render_live_settings(disabled: bool) -> None:
    """Offer what every live transcript starts with; kept across sessions.

    In the Live tab's own Settings box, closed until it is opened (the owner,
    2026-12-06 evening: "a folding box called Settings on the Live tab, where
    I set everything and close it"); the Settings tab keeps what holds for
    the whole app. Each setting has one place: this box, the pause that ends
    a paragraph and the microphone included (the owner, later that evening:
    "move this up into the settings"). The box is drawn whether a session
    runs or not, so the pause is changed here while one listens too. A
    session started from the command line takes them as well, but the
    microphone, which holds for this page's sessions only. The names and
    terms have their field here again (it was hidden on 2026-12-06 and the
    names came from ``LIVE_KEYWORDS`` alone; the owner, 2026-12-08: "put the
    names field back in Settings"): it shows what is given to the model, and
    until it is changed that is what ``.env`` names.

    Args:
        disabled: True while a job runs, so a change cannot stop it.
    """
    languages, _, who = _live_settings()
    chosen = live.chosen_settings()
    first, second = st.columns(2)
    first.text_input(
        "Languages of the meetings",
        key=live.PREFERENCE_LANGUAGES,
        placeholder="any language",
        on_change=_save_live_languages,
        disabled=disabled,
        help=(
            "Language codes separated by commas, for example `en, de`. Left "
            "empty, the model recognises the language itself; name them when "
            "your meetings are always in the same few. Naming the languages "
            "does not change the price. The model takes: "
            f"{', '.join(LIVE_LANGUAGES)}."
        ),
    )
    second.selectbox(
        "The model's delay",
        options=list(LIVE_DELAYS),
        key=live.PREFERENCE_DELAY,
        on_change=_save_preference,
        args=(live.PREFERENCE_DELAY,),
        disabled=disabled,
        help=(
            "How long the model waits for more of the sentence before it "
            "writes a word: with a longer delay the words come later and, "
            "by OpenAI's description, fewer of them are wrong. Where a "
            "paragraph ends does not depend on it (that is the pause in "
            "the speech), nor does the price. `low` is the only level the "
            "app has been tried with so far."
        ),
    )
    unknown = _language_codes(languages)[1]
    if unknown:
        st.error(
            f"Not a language the live model takes: {', '.join(unknown)}. "
            "It was not saved."
        )
    # As tall as its names, so that all that is sent is in sight.
    _preference(
        live.PREFERENCE_KEYWORDS, ", ".join(split_list(get_settings().live_keywords))
    )
    st.text_area(
        "Names and terms to recognise",
        key=live.PREFERENCE_KEYWORDS,
        placeholder="none",
        height="content",
        on_change=_save_live_keywords,
        disabled=disabled,
        help=(
            "People, products, clients, systems: what the model would "
            "otherwise mishear, separated by commas. All of them are given "
            "to the live model when a session starts; left empty, none are. "
            "Until you change it, this is what `LIVE_KEYWORDS` in `.env` "
            "names. Naming them does not change the price. `live --keyword` "
            "on the command line gives one session its own instead."
        ),
    )
    st.session_state.setdefault("live_who_box", who)
    st.session_state.setdefault(
        "live_quiet_box", min(chosen.quiet_stop_minutes, LIVE_MAX_MINUTES)
    )
    st.session_state.setdefault("live_window_box", chosen.window)
    st.session_state.setdefault("live_window_stay_box", chosen.window_stay)
    # These two are switched from the small window's own menu as well (a
    # click with the right button on it): the page shows what is kept, not
    # what it showed last.
    st.session_state["live_window_mark_box"] = chosen.window_mark
    st.session_state["live_window_private_box"] = chosen.window_private
    st.session_state.setdefault("live_window_hotkey_box", chosen.window_hotkey)
    st.session_state.setdefault("live_microphone", True)
    first, second = st.columns(2)
    with first:
        _live_pause_input(disabled)
    second.number_input(
        "Stop after this many quiet minutes",
        min_value=0.0,
        max_value=LIVE_MAX_MINUTES,
        step=1.0,
        format="%g",
        key="live_quiet_box",
        on_change=_save_live_quiet_stop,
        disabled=disabled,
        help=(
            "A session ends by itself once nothing has been said for this "
            "long, so one that was forgotten after the meeting does not go "
            "on listening. **0** means never. Waiting is free (silence is "
            "not sent), and a stop in the middle of a meeting loses the "
            "rest of it, so keep it well above the longest silence of a "
            "real meeting. A pause counts as quiet. A video or music with "
            "words keeps a session alive; every session ends after four "
            "hours whatever happens."
        ),
    )
    st.checkbox(
        "Also listen to the microphone (your own voice)",
        key="live_microphone",
        disabled=disabled,
        help=(
            "Without it only what the speakers play is heard, and who speaks "
            "is not marked. Holds for the sessions started on this page until "
            "it is opened anew; `live --no-microphone` on the command line."
        ),
    )
    st.checkbox(
        "Mark who speaks (Me / Them)",
        key="live_who_box",
        on_change=_save_live_who,
        disabled=disabled,
        help=(
            "Each paragraph begins with **Me:** when the microphone was "
            "loud and the speakers were not, with **Them:** when the "
            "speakers were, and with **Both:** when the two could not be "
            "told apart. A paragraph also ends where the other side takes "
            "over. No extra model and no extra cost; it needs the "
            "microphone. Everybody on the other side of a call is **Them**: "
            "their voices come out of the same speakers."
        ),
    )
    st.checkbox(
        "Show a small window while it listens",
        key="live_window_box",
        on_change=_save_live_window,
        disabled=disabled,
        help=(
            "A small window on top of the others for as long as a session "
            "runs, whoever started it. It is one short row: how long it has "
            "listened, two thin bars for how loud the two sides are, **Copy "
            "all** (**Copy part** while something is selected), an arrow, a "
            "pause sign (then a triangle to go on) and a red square to stop. "
            "The arrow drops the whole transcript down under the row, in a "
            "window as wide as the row: who said what and when, to read back "
            "with the mouse wheel, select and copy; the same arrow, turned "
            "up, shuts it. Open, the window is pulled larger or smaller with "
            "the mouse by any side or corner; the next time it is as high as "
            "you left it and as wide as its row again. Drag it by its row "
            "wherever it is not in the way; ✕ or the shortcut below hides it "
            "(the session goes on; the shortcut shows it again, and so does "
            "**Show the small window** beside Stop while a session runs). The "
            "three dots at the row's left end, or a click with the right "
            "button on the row, open a small menu: the two switches below, "
            "hiding, and its size and place as at first. When a session ends "
            "by itself or fails, the window stays and says why."
        ),
    )
    st.checkbox(
        "Open the small window when the app starts",
        key="live_window_stay_box",
        on_change=_save_live_window_stay,
        disabled=disabled,
        help=(
            "The small window comes up with the app and stands there while "
            "nothing is listened to, as the same short row with a green "
            "**Start** in the red square's place: one press starts a live "
            "transcript with what this Settings box keeps (the microphone is "
            "listened to), without opening the browser. It shows every "
            "session that runs, however it was started. Start is back as "
            "soon as a session is over, and how it ended is said under the "
            "row for a few seconds. Open or shut, the window stays as you "
            "left it: open, the transcript of the session that was just "
            "over stays under the row. While "
            "nothing runs, its arrow lists the last live sessions that "
            "History keeps; a click on one opens its text, and **Copy all** "
            "copies it. ✕ or the shortcut hides it; **Close the window** in "
            "its menu closes it until the app starts again or **Show the "
            "small window** on this tab is pressed. Switched off, a window "
            "comes up only with a session, as the switch above says."
        ),
    )
    st.checkbox(
        "Mark button in the small window",
        key="live_window_mark_box",
        on_change=_save_live_window_mark,
        disabled=disabled,
        help=(
            "**Mark** writes a 📌 line with the time into the transcript, a "
            "moment to come back to. It stands in the window's row, left of "
            "**Copy all**. Off unless you switch it on, here or in the "
            "window's own menu (a click with the right button on it); "
            "`live --mark` marks either way."
        ),
    )
    st.checkbox(
        "Keep the small window out of screenshots and screen sharing",
        key="live_window_private_box",
        on_change=_save_live_window_private,
        disabled=disabled,
        help=(
            "Windows leaves the window out of screenshots, recordings and "
            "screen sharing, so the words of the meeting are not shown to the "
            "others when you share your screen. Switch it off to take a "
            "picture of the window: one that is already there follows within "
            "a second. The window's own menu (a click with the right button "
            "on it) has the same switch. Needs Windows 10 (version 2004) or "
            "later."
        ),
    )
    first, _ = st.columns(2)
    first.text_input(
        "Shortcut that hides and shows the small window",
        key="live_window_hotkey_box",
        placeholder="none",
        on_change=_save_live_window_hotkey,
        disabled=disabled,
        help=(
            "Works from any program while a session's window is there: "
            "pressed once the window is gone, pressed again it is back. Keys "
            "joined by `+`, for example `ctrl+shift+space`, `alt+f9` or "
            "`ctrl+\\`: **ctrl**, **alt**, **shift** and **win** with a "
            "letter, a digit, **F1** to **F24**, **space** or `\\`. On a "
            "keyboard with AltGr leave out **ctrl+alt** with a letter. Left "
            "empty there is no shortcut, and ✕ closes the window instead of "
            "hiding it. Holds from the next session on; when another program "
            "has the same keys, the window goes without."
        ),
    )
    typed = st.session_state.live_window_hotkey_box.strip()
    if typed and hotkey.parse(typed) is None:
        st.error(
            f"Not a shortcut the app takes: {typed}. It was not saved. Write "
            "it like `ctrl+shift+space` or `alt+f9`."
        )
    st.caption(
        "Kept from one session to the next, and taken by `live` on the command "
        "line too. A session that is running keeps what it started with, "
        "except the pause that ends a paragraph, which it takes from its next "
        "pause on, and whether its window is left out of screenshots, which "
        "it takes within a second; anything else changed here holds from the "
        "next Start."
    )


def make_progress_callback(container: Any) -> ProgressCallback:
    """Return a callback that draws pipeline progress into one placeholder.

    The placeholder must be created by the run that uses it. One cached in
    ``session_state`` pointed, from the second run on, at whatever element now
    sat at its old position: the completion message vanished, and after a
    layout change the progress box replaced a widget.

    Args:
        container: An ``st.empty()`` created for this run.

    Returns:
        A callback accepting ``status`` / ``message`` (/ ``progress``) payloads.
    """

    def update(progress_info: dict[str, Any]) -> None:
        status = progress_info["status"]
        with container.container():
            if status in ("info", "start"):
                st.info(progress_info["message"])
            elif status == "progress":
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.progress(progress_info["progress"])
                with col2:
                    st.info(progress_info["message"])
            elif status == "complete":
                st.success(progress_info["message"])
            elif status == "error":
                st.error(progress_info["message"])

    return update


def _is_protected(path: Path) -> bool:
    """Return True for a path that holds, or lies inside, data that must survive.

    Args:
        path: An entry of the temp or upload folder.

    Returns:
        True when it is, contains or sits inside the history or model folder
        (possible when DATA_DIR or WHISPER_MODEL_DIR point inside TEMP_DIR).
    """
    settings = get_settings()
    resolved = path.resolve()
    for keep in (settings.data_dir.resolve(), settings.whisper_model_dir.resolve()):
        if resolved.is_relative_to(keep) or keep.is_relative_to(resolved):
            return True
    return False


def clean_temp_files() -> None:
    """Remove working files from temp/ and uploads/ (history DB is untouched).

    A button callback, so it runs before the page is drawn: nothing on the page
    can point at a deleted file, and no mid-script rerun resets widgets drawn
    later (open History entries). Saved parts of unfinished runs live in temp/
    too, so they go as well — which is why nothing is deleted while any
    transcription is running, in this tab or another one.
    """
    st.session_state.clean_asked = None
    if checkpoints.any_active_run():
        st.session_state.clean_message = (
            "warning",
            "A transcription is running (possibly in another tab, or started "
            "from the command line) — clean up when it has finished.",
        )
        return
    if live.is_running():
        # Its lock, status and stop file are in temp/ too: on Windows the
        # cleanup would stop halfway at the locked file, elsewhere it would
        # take the running session's files from under it.
        st.session_state.clean_message = (
            "warning",
            "A live transcript is running — stop it on the Live tab (or with "
            "`live --stop`), then clean up.",
        )
        return
    settings = get_settings()
    try:
        for directory in (settings.temp_dir, settings.upload_dir):
            for path in directory.iterdir():
                if _is_protected(path):
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
    except OSError as exc:
        logger.warning("Cleanup failed: %s", exc)
        st.session_state.clean_message = ("error", f"Error during cleanup: {exc}")
        return
    for key in (
        *_RUN_STATE_KEYS,
        *_QUEUE_KEYS,
        "original_filename",
        "upload_id",
        "source_version",
    ):
        st.session_state[key] = None
    # Empty the uploader and the folder pick too (a new uploader key is a new,
    # empty widget), or the next click would extract the same file again.
    st.session_state.uploader_generation = (
        st.session_state.uploader_generation or 0
    ) + 1
    st.session_state.folder_file = None
    st.session_state.clean_message = ("success", "Temporary files cleaned.")


def _track_source(
    source_id: str, name: str, version: tuple[int, int] | None = None
) -> None:
    """Reset the previous file's state when a different file is chosen.

    Keyed on the upload's ``file_id`` (or a folder file's path), not its name:
    phones and screen recorders reuse names, and a new ``call.wav`` used to be
    ignored in favour of the previous one — transcribed, billed and saved under
    the new upload.

    Args:
        source_id: What identifies the chosen file.
        name: Its file name.
        version: A folder file's size and time when chosen, to notice a change.
    """
    if st.session_state.upload_id != source_id:
        for key in _RUN_STATE_KEYS:
            st.session_state[key] = None
        st.session_state.upload_id = source_id
        st.session_state.source_version = version
    st.session_state.original_filename = name


def _make_preview(source: Path, stem: str) -> Path | None:
    """Make a small MP3 for the player; a failure only loses the player.

    Args:
        source: Audio or WAV file to encode.
        stem: File stem for the preview.

    Returns:
        The preview path, or ``None`` if it could not be made.
    """
    try:
        return audio.to_preview(source, get_settings().temp_dir / f"{stem}_preview.mp3")
    except AppError as exc:
        logger.warning("No preview for %s: %s", source, exc)
        return None


def prepare_audio(name: str, is_audio: bool, obtain: Callable[[], Path]) -> None:
    """Make the chosen media ready for transcription (run once per file).

    Audio files are used as they are; videos have their audio track extracted.
    Videos, formats browsers cannot play (AMR, WMA, AIFF) and large files also
    get a small MP3 preview for the player. Paths are stored in session state.

    Args:
        name: The file's name.
        is_audio: True if the file is an audio file.
        obtain: Returns the file on disk: an upload is saved to ``uploads/``
            first, a file from a folder is used where it lies.
    """
    prepared: Path | None = st.session_state.audio_path
    video: Path | None = st.session_state.video_path
    if (
        prepared is not None
        and prepared.exists()
        and (is_audio or (video is not None and video.exists()))
    ):
        return
    # Not prepared yet, or a working copy was deleted meanwhile (they are
    # cleared after a day — an upload's copy can go a little before its WAV):
    # prepare it again from the source.
    extension = Path(name).suffix.lower().lstrip(".")
    try:
        if is_audio:
            source = obtain()
            stem = _safe_stem(source.name)
            size_mb = source.stat().st_size / (1024 * 1024)
            if extension in BROWSER_UNPLAYABLE_AUDIO or size_mb > PREVIEW_ABOVE_MB:
                with st.spinner("Preparing a playable preview…", show_time=True):
                    st.session_state.preview_path = _make_preview(source, stem)
            else:
                st.session_state.preview_path = source
            st.session_state.audio_path = source
        else:
            with st.spinner("Extracting audio from video...", show_time=True):
                source = obtain()
                # After the copy, not the upload: of two uploads named alike each
                # has a copy of its own, and so its own WAV and MP3 as well.
                stem = _safe_stem(source.name)
                # Kept so on-screen context can go back to the video for frames.
                st.session_state.video_path = source
                wav = audio.to_wav(source, get_settings().temp_dir / f"{stem}.wav")
                st.session_state.preview_path = _make_preview(wav, stem)
                st.session_state.audio_path = wav
    except (AppError, OSError) as exc:
        # OSError: the source itself is gone (moved or deleted meanwhile).
        st.error(f"Error preparing audio: {exc}")


@st.cache_data(show_spinner="Reading the sound…")
def _audio_loudness(path: str, size: int, mtime_ns: int) -> tuple[list[float], float]:
    """Measure a recording's loudness per stretch, once per version of the file.

    Args:
        path: The audio the run will transcribe.
        size: Its size, part of the cache key.
        mtime_ns: Its modification time, likewise.

    Returns:
        :func:`waveform.loudness` of the file, or no levels and a length of 0
        when its sound cannot be read — the page then shows no slider.
    """
    del size, mtime_ns  # cache key only
    try:
        return waveform.loudness(Path(path))
    except AppError as exc:
        logger.warning("No picture of the sound for %s: %s", path, exc)
        return [], 0.0


def _as_clock(seconds: int) -> clock_time:
    """Return a number of seconds as a time of day, for the trim slider.

    Args:
        seconds: Whole seconds from the start of the recording (under a day).

    Returns:
        The same point as a clock time.
    """
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return clock_time(hours, minutes, secs)


def _as_seconds(moment: clock_time) -> int:
    """Return a trim slider value as seconds from the start of the recording.

    Args:
        moment: A clock time from the slider.

    Returns:
        Whole seconds.
    """
    return moment.hour * 3600 + moment.minute * 60 + moment.second


def _reset_trim(key: str, whole: tuple[clock_time, clock_time]) -> None:
    """Put the trim slider back to the whole recording (a button callback).

    Args:
        key: The slider's session-state key.
        whole: Its two ends.
    """
    st.session_state[key] = whole


def _stretch_ok(span: tuple[int, int] | None, duration: float) -> bool:
    """Return whether a run can be started with this stretch.

    Args:
        span: The chosen stretch, or ``None`` for the whole recording.
        duration: The recording's length in seconds.

    Returns:
        False when less than a second of the recording is left: the slider's
        ends sit together, or its last second (the length rounded up) holds
        only a fraction of one.
    """
    return span is None or min(span[1], duration) - span[0] >= 1


def _trim_caption(span: tuple[int, int] | None, duration: float) -> str:
    """Say what the run will be sent.

    Args:
        span: The chosen stretch in seconds, or ``None`` for the whole recording.
        duration: The recording's length in seconds.

    Returns:
        One sentence for the caption under the player.
    """
    total = _format_length(duration)
    if span is None:
        return f"The whole recording, **{total}**, is sent."
    start, end = span
    kept = end - start
    return (
        f"**{_format_length(start)} – {_format_length(end)}** is sent: "
        f"{_format_length(kept)} of {total}; "
        f"{_format_length(max(0.0, duration - kept))} left out — not sent, "
        "not paid for."
    )


def render_audio(
    preview: Path | None, audio_path: Path | None, disabled: bool
) -> tuple[tuple[int, int] | None, bool]:
    """Draw the player, the sound, and the slider that leaves part of it out.

    The slider is a widget of its own per recording (its key carries the
    recording's id), so a new recording starts with all of it chosen.

    Args:
        preview: The file the player plays, if one could be made.
        audio_path: The audio the run will transcribe, once prepared.
        disabled: True while a job runs.

    Returns:
        The stretch — ``(start, end)`` in seconds when part of the recording
        is left out; ``None`` for the whole recording, and when there is no
        slider because the sound could not be read — and whether a run may
        start with it (:func:`_stretch_ok`).
    """
    levels: list[float] = []
    duration = 0.0
    if audio_path and audio_path.exists():
        stat = audio_path.stat()
        levels, duration = _audio_loudness(
            str(audio_path), stat.st_size, stat.st_mtime_ns
        )
    span: tuple[int, int] | None = None
    # The slider's last second is the length rounded up (a clock holds no
    # fractions); a recording of a day or longer gets no slider.
    last = ceil(duration)
    sliding = bool(levels) and 0 < last < TRIM_CLOCK_LIMIT_SECONDS
    if sliding:
        whole = (_as_clock(0), _as_clock(last))
        key = f"trim_{st.session_state.upload_id}"
        stored = st.session_state.get(key)
        if not stored or not (whole[0] <= stored[0] <= stored[1] <= whole[1]):
            # A fresh recording, or one that changed on disk under the slider.
            st.session_state[key] = whole
        chosen = st.slider(
            "Transcribe from – to",
            min_value=whole[0],
            max_value=whole[1],
            step=timedelta(seconds=TRIM_STEP_SECONDS),
            format="H:mm:ss",
            key=key,
            disabled=disabled,
            help=(
                "Drag the ends to leave out the start or the end of the "
                "recording — minutes recorded by mistake, or an empty tail after "
                "the meeting. Only the part between them is sent and paid for; "
                "its times in the transcript stay the recording's own. The arrow "
                "keys move an end by a second."
            ),
        )
        start, end = _as_seconds(chosen[0]), _as_seconds(chosen[1])
        if (start, end) != (0, last):
            span = (start, end)
        st.image(waveform.picture(levels, (start / last, end / last)), width="stretch")
    if preview and preview.exists():
        # st.audio labels everything audio/wav unless told otherwise; browsers
        # sniff raw uploads fine, so only the MP3 previews this app makes get
        # their real type (the OS registry is unreliable).
        mime = "audio/mpeg" if preview.suffix == ".mp3" else "audio/wav"
        st.audio(
            str(preview),
            format=mime,
            start_time=span[0] if span else 0,
            end_time=span[1] if span else None,
        )
    ok = _stretch_ok(span, duration)
    if sliding:
        if not ok:
            st.warning(
                "Nothing is left to transcribe — move the ends of the slider apart."
            )
        else:
            # The length as the slider shows it: whole seconds, rounded up.
            st.caption(_trim_caption(span, last))
        if span is not None:
            st.button(
                "Whole recording",
                on_click=_reset_trim,
                args=(key, whole),
                disabled=disabled,
            )
    return span, ok


@st.cache_data(show_spinner=False)
def _video_length(video_path: str, size_bytes: int) -> float:
    """Return a video's duration in seconds, cached across reruns.

    Args:
        video_path: Path to the video file.
        size_bytes: File size, part of the cache key so a replaced file is
            probed again rather than reusing a stale duration.

    Returns:
        Duration in seconds, or 0.0 when it cannot be determined.
    """
    del size_bytes  # cache key only
    return frames.video_duration(Path(video_path))


def _format_cost(cost: float | None) -> str:
    """Phrase an estimated cost for a caption.

    Args:
        cost: Estimated cost in USD, or None when the model has no known price.

    Returns:
        A short phrase that reads naturally in parentheses.
    """
    if cost is None:
        return "cost unknown"
    if cost < 0.01:
        return "well under a cent"
    return f"about ${cost:.2f}"


@st.cache_data(show_spinner=False)
def _video_frame_size(video_path: str, size_bytes: int) -> tuple[int, int]:
    """Return a video's width and height, cached across reruns.

    Args:
        video_path: Path to the video file.
        size_bytes: File size, part of the cache key (see :func:`_video_length`).

    Returns:
        ``(width, height)``, or ``(0, 0)`` when it cannot be determined.
    """
    del size_bytes  # cache key only
    return frames.video_frame_size(Path(video_path))


def _format_ceiling(cost: float | None) -> str:
    """Phrase the most a number of screenshots can cost, for a caption.

    Args:
        cost: Estimated cost in USD, or None when the model has no known price.

    Returns:
        E.g. ``up to $0.07``, its dollar sign escaped for Markdown: a caption
        with two of them showed the text between as a formula, without the
        signs. ``under a cent`` for less.
    """
    if cost is None:
        return "cost unknown"
    if cost < 0.01:
        return "under a cent"
    return f"up to \\${cost:.2f}"


def _scan_dir(video_path: Path) -> Path:
    """Return where the scan of a video is kept (named after its content).

    Args:
        video_path: The uploaded video.

    Returns:
        A folder under ``temp_dir``, removed by clean-up or after a day.
    """
    return runs.scan_dir(video_path, _digest)


def _video_subject(length: str, clipped: bool) -> str:
    """Name what a screenshot caption counts over.

    Args:
        length: The counted stretch as a clock string.
        clipped: Whether that is only part of the video.

    Returns:
        E.g. ``this 1:01:40 video`` or ``the chosen 47:12 of this video``.
    """
    return f"the chosen {length} of this video" if clipped else f"this {length} video"


def _scanned_estimate(
    scan: dict[str, Any], interval: float, model: str, detail: str, clipped: bool
) -> str:
    """Say exactly how many screenshots a run will describe, and the cost.

    Args:
        scan: The video's scan — of the chosen stretch only, when ``clipped``.
        interval: Chosen maximum seconds between screenshots.
        model: Selected vision model.
        detail: Selected image fidelity.
        clipped: Whether only part of the video is transcribed.

    Returns:
        A caption with the count the run will use — the same selection.
    """
    cap = frames.max_frames_setting()
    # select_from_scan is exactly these candidates capped; the run calls it.
    candidates = frames.candidates_from_scan(scan, interval)
    chosen = frames.cap_frame_count(candidates, cap)
    tokens = (
        vision.frame_tokens(scan["width"], scan["height"]) if scan["width"] else None
    )
    cost = _format_cost(vision.estimate_frame_cost(len(chosen), model, detail, tokens))
    subject = _video_subject(_format_length(scan["duration"]), clipped)
    if len(candidates) > len(chosen):
        return (
            f"One every {interval:.0f} s would give {len(candidates)} screenshots, "
            f"over the {cap}-screenshot limit, so **{len(chosen)}** will be "
            f"described, spread evenly over it ({cost}) — counted from a "
            f"scan of {subject}."
        )
    used = frames.effective_interval(scan["duration"], interval, max_frames=0)
    return (
        f"**{len(chosen)}** screenshots will be described ({cost}) — counted from "
        f"a scan of {subject}: every screen change, plus a look every "
        f"{used:.0f} s when nothing changed, with repeats of the same picture "
        "left out."
    )


def _screenshot_estimate(
    interval: float,
    model: str,
    detail: str,
    scan: dict[str, Any] | None = None,
    span: tuple[int, int] | None = None,
) -> str:
    """Describe how many screenshots the current settings will take.

    Args:
        interval: Chosen maximum seconds between screenshots.
        model: Selected vision model.
        detail: Selected image fidelity.
        scan: The video's scan; exact when given, a rough guess otherwise.
        span: The stretch of the video to transcribe, when not all of it:
            only its screenshots are described.

    Returns:
        A caption stating the count and cost, and saying so plainly when the
        frame cap overrides the chosen interval.
    """
    if scan is not None:
        if span is not None:
            scan = frames.clip_scan(scan, span)
        return _scanned_estimate(scan, interval, model, detail, span is not None)
    video_path: Path | None = st.session_state.get("video_path")
    cap = frames.max_frames_setting()

    duration = 0.0
    # Frames are described at the video's own size, so a 1440p or 4K screen
    # costs more per screenshot than the Full HD assumed without it.
    tokens: int | None = None
    ready = bool(video_path and video_path.exists())
    if ready:
        size_bytes = video_path.stat().st_size
        duration = _video_length(str(video_path), size_bytes)
        if span is not None and duration > 0:
            duration = max(0.0, min(duration, span[1]) - span[0])
        width, height = _video_frame_size(str(video_path), size_bytes)
        if width and height:
            tokens = vision.frame_tokens(width, height)

    def most(count: int) -> str:
        return _format_ceiling(vision.estimate_frame_cost(count, model, detail, tokens))

    if duration <= 0:
        if ready:
            return (
                f"At most **{cap}** screenshots per video ({most(cap)}) — this file "
                "does not say how long it is."
            )
        return (
            f"At most **{cap}** screenshots per video ({most(cap)}). The count for "
            "your video appears once it has been prepared."
        )

    subject = _video_subject(_format_length(duration), span is not None)
    fewer = (
        "Usually far fewer: a picture that repeats the one before is not "
        "described again. The exact number shows during the run."
    )
    # One per look at the screen, if every look shows a new picture.
    used = frames.effective_interval(duration, interval, max_frames=0)
    looks = int(duration // used) + 1
    if looks > cap:
        # The cap is binding, so the chosen interval is not what will happen.
        # Spell out the substitution rather than quietly applying it.
        return (
            f"At most **{cap}** screenshots ({most(cap)}), the limit per video: one "
            f"every {interval:.0f} s would give {looks} for {subject}, "
            f"so they are spread evenly over it. {fewer}"
        )
    text = (
        f"At most **{looks}** screenshots ({most(looks)}) — one every {used:.0f} s of "
        f"{subject}, if each look shows a new picture."
    )
    # A screen that changes faster is caught too, one picture per burst window.
    busiest = min(cap, int(duration // FRAME_MIN_INTERVAL_SECONDS) + 1)
    if busiest > looks:
        text += (
            " A screen that changes faster (scrolling, a video) can add more, up "
            f"to {busiest} ({most(busiest)})."
        )
    return f"{text} {fewer}"


def render_visual_options(
    source_type: str, disabled: bool = False, span: tuple[int, int] | None = None
) -> dict[str, Any] | None:
    """Offer on-screen context for video uploads.

    Args:
        source_type: Either ``"audio"`` or ``"video"``.
        disabled: True while a job runs.
        span: The stretch of the video to transcribe, when not all of it.

    Returns:
        The chosen settings (``model``, ``detail``, ``interval``), or ``None``
        when the feature is switched off or unavailable.
    """
    if source_type != "video":
        return None

    enabled = st.checkbox(
        ":material/desktop_windows: Describe what's on screen (slides, diagrams, code)",
        value=False,
        disabled=disabled,
        help=(
            "Extracts the frames where the picture changed and has a vision "
            "model describe them. Each note is placed in the transcript at its "
            "time — exactly with whisper-1 or the Local engine, approximately "
            "(~M:SS) with gpt-4o-transcribe. Needs an OpenAI API key even when "
            "transcribing locally."
        ),
    )
    video_path: Path | None = st.session_state.get("video_path")
    ready = bool(video_path and video_path.exists())
    if not enabled:
        return None
    if not resolve_openai_key():
        st.warning(
            "On-screen context needs an OpenAI API key — add one on the Settings tab."
        )
        return None
    # The video is scanned by the run, not here: ticking the box used to wait
    # for the scan (about a minute and a half per hour of video) before the
    # slider appeared. The caption gives a ceiling instead. While a job runs,
    # a scan stored by an earlier run of this video gives the exact count.
    scan: dict[str, Any] | None = None
    if ready and disabled:
        scan = frames.load_scan(_scan_dir(video_path))

    vision_model = st.selectbox(
        "Vision model",
        options=VISION_MODELS,
        index=0,
        disabled=disabled,
        help="The cheaper model is usually enough to read slide headings.",
    )
    detail = st.radio(
        "Image detail",
        options=FRAME_DETAIL_LEVELS,
        index=FRAME_DETAIL_LEVELS.index(DEFAULT_FRAME_DETAIL),
        horizontal=True,
        disabled=disabled,
        help=(
            "Measured with the gpt-5.4 models: **low** and **high** use the same "
            "number of tokens, so they cost the same."
        ),
    )
    interval = st.slider(
        "Screenshot at least every (seconds)",
        min_value=FRAME_INTERVAL_MIN_SECONDS,
        max_value=FRAME_INTERVAL_MAX_SECONDS,
        value=int(FRAME_MAX_INTERVAL_SECONDS),
        step=FRAME_INTERVAL_STEP_SECONDS,
        disabled=disabled,
        help=(
            "How often the screen is looked at, even when nothing changed. A "
            "change of screen noticed in between is taken too (at most one per "
            "2 s), and a look that shows the same picture as the one before is "
            "not sent. A smaller number catches short slides and puts their notes "
            "closer to when they appeared; it costs more only when the screen "
            "really changes more often."
        ),
    )

    st.caption(_screenshot_estimate(float(interval), vision_model, detail, scan, span))
    return {"model": vision_model, "detail": detail, "interval": float(interval)}


def collect_visual_notes(
    visual: dict[str, Any],
    progress_callback: ProgressCallback,
    notices: list[tuple[str, str]],
    stop_on_account_error: bool,
    spent: list[dict[str, Any]] | None = None,
    used: list[str] | None = None,
    span: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Describe what the uploaded video shows (:func:`runs.collect_visual_notes`).

    Args:
        visual: Settings from :func:`render_visual_options` (``model``,
            ``detail``, ``interval``).
        progress_callback: Where to report per-frame progress.
        notices: Messages for the user are appended here.
        stop_on_account_error: Raise account errors instead of warning.
        spent: Usage records of the descriptions are appended here.
        used: The cache names of the selected frames are appended here.
        span: The stretch of the video to transcribe, when not all of it.

    Returns:
        Notes with ``time`` and ``description`` (possibly empty), and whether
        every screenshot was described.

    Raises:
        OpenAIAccountError: If OpenAI refuses the key or the account and
            ``stop_on_account_error`` is set.
    """
    return runs.collect_visual_notes(
        st.session_state.video_path,
        resolve_openai_key(),
        visual,
        notices,
        stop_on_account_error,
        _run_hooks(progress_callback),
        spent=spent,
        used=used,
        span=span,
    )


@contextmanager
def _spinner(message: str) -> Iterator[None]:
    """Show a spinner with its running time around a long step of a run."""
    with st.spinner(message, show_time=True):
        yield


def _run_hooks(progress: ProgressCallback) -> runs.RunHooks:
    """Return how a run talks to this page: spinners, cached models and hashes.

    Args:
        progress: Where the run reports its progress.

    Returns:
        The hooks for :func:`runs.run`.
    """
    return runs.RunHooks(
        progress=progress,
        stage=_spinner,
        load_local_model=_load_local_model,
        digest=_digest,
        parts_hint=lambda request, total, _digest_fn: _saved_parts_hint(
            request.model, total, request.span
        ),
        title_setting=_title_preferences,
    )


class _SessionResults:
    """Where a run leaves its results: the session state, one write per result.

    Each write is a Streamlit call, and so a point where Stop takes effect —
    :mod:`runs` sets its results one by one for exactly that reason.
    """

    _KEYS: ClassVar[dict[str, str]] = {
        "cost": "run_cost",
        "title": "run_title",
        "row_id": "run_row_id",
        "notices": "run_notices",
    }

    def __setattr__(self, name: str, value: Any) -> None:
        """Store one result under its session-state key."""
        st.session_state[self._KEYS.get(name, name)] = value


def _load_local_model(model: str) -> Any:
    """Load a local Whisper model under a spinner that says what is happening.

    Args:
        model: The local model size.

    Returns:
        The loaded ``faster_whisper.WhisperModel``.
    """
    settings = get_settings()
    if _model_is_cached(model):
        spinner_msg = f"Loading model '{model}'…"
    else:
        size = LOCAL_MODEL_SIZES_MB.get(model)
        hint = f" (~{size:.0f} MB)" if size else ""
        spinner_msg = f"Downloading '{model}'{hint} — first run only, please wait…"
    with st.spinner(spinner_msg, show_time=True):
        return load_whisper_model(
            model, settings.local_device, settings.local_compute_type
        )


def run_transcription(
    provider: str,
    model: str,
    with_timestamps: bool,
    source_type: str,
    visual: dict[str, Any] | None = None,
    span: tuple[int, int] | None = None,
    verify: str | None = None,
    batched: bool = False,
) -> None:
    """Run the selected provider's pipeline and store result paths.

    The run itself is :func:`runs.run`, shared with the command line; this
    gives it the page's file, key and title setting, and a sink that writes
    its results to the session state. Messages for the user are stored in
    ``run_notices`` rather than drawn directly, because the page reruns as
    soon as the job ends.

    Args:
        provider: OpenAI API or local provider.
        model: Selected model (API model name, or local model size).
        with_timestamps: Whether to generate timestamps/subtitles.
        source_type: Either ``"audio"`` or ``"video"``.
        visual: On-screen context settings, or None to skip that step.
        span: ``(start, end)`` in seconds when only that stretch of the
            recording is transcribed and described.
        verify: The local Whisper model to check an OpenAI transcript
            against, or None.
        batched: Decode the local pass (the Local engine's run, or the
            cross-check) in batches.
    """
    temp_dir = get_settings().temp_dir
    base_name = _safe_stem(st.session_state.original_filename)
    request = runs.RunRequest(
        filename=st.session_state.original_filename,
        source_type=source_type,
        audio_path=st.session_state.audio_path,
        video_path=st.session_state.video_path,
        transcript_path=temp_dir / f"transcript_{base_name}.txt",
        srt_path=temp_dir / f"transcript_{base_name}.srt",
        provider=provider,
        model=model,
        with_timestamps=with_timestamps,
        visual=visual,
        span=span,
        verify=verify,
        batched=batched,
        api_key=resolve_openai_key(),
        local_available=LOCAL_AVAILABLE,
    )
    hooks = _run_hooks(make_progress_callback(st.empty()))
    runs.run(request, _SessionResults(), hooks)


def render_run_notices() -> None:
    """Show the messages the last run left (errors, warnings, hints)."""
    for level, message in st.session_state.run_notices or []:
        getattr(st, level)(message)


def _request_job() -> None:
    """Record a job; the run this click triggers draws the page locked and runs it.

    A callback rather than ``if st.button(...): st.rerun()``: a rerun from the
    middle of the script dropped the state of every widget drawn after Start,
    closing any open History entry. The settings are not captured here: a
    Start clicked while the page was still busy (scanning the video) carried
    the settings of the run before, without on-screen context. The job run
    reads them from the widgets it draws itself.
    """
    st.session_state.job = {"params": None, "worker": None}
    st.session_state.run_notices = None
    # A fresh tally of the files a queue gets through from this click on.
    st.session_state.queue_finished = None


def _saved_parts_hint(
    model: str, total: int | None = None, span: tuple[int, int] | None = None
) -> str:
    """Say how much of an unfinished run is really saved.

    Counted on disk rather than promised: the saved parts can be gone (another
    tab cleaned up, a disk error), and then Start would pay for them again.

    Args:
        model: The transcription model of the run.
        total: Parts in the recording, when known.
        span: The stretch of the recording the run was for, if not all of it.

    Returns:
        One sentence for the notice.
    """
    return runs.saved_parts_hint(
        st.session_state.audio_path,
        model,
        total,
        span,
        digest=_digest,
        retry="press Start",
        retry_verb="Start",
    )


def _stopped_notice(job: dict[str, Any]) -> list[tuple[str, str]]:
    """Explain a job whose run was stopped before it finished.

    Args:
        job: The abandoned job.

    Returns:
        The notices to show under Start.
    """
    params = job["params"]
    if params and params["provider"] == PROVIDER_OPENAI:
        hint = _saved_parts_hint(params["model"], span=params.get("span"))
    else:
        hint = "Press Start to run it again."
    return [
        ("warning", f"The last run was stopped before it finished. {hint}"),
        *_queue_notices(),
    ]


def _request_stop() -> None:
    """Ask the running job to stop (the Stop button's callback).

    The click is a rerun request, which stops the job's script at its next
    Streamlit call — after the request in flight has returned and been saved.
    With ``runner.fastReruns`` (Streamlit's default) the rerun starts at once
    in a new thread while the old one finishes: the page stays locked, says
    "Stopping — waiting…", and the watchdog retires the job once that thread
    has ended — the toolbar Stop's path. Without it, the rerun runs in the
    job's own thread after the stop, and :func:`_settle_job` retires the job
    there instead of letting the rerun start it again. A click that arrives
    after the job has finished is ignored.
    """
    if st.session_state.job is not None:
        st.session_state.stop_requested = True


def _owns_job() -> bool:
    """Return True when this run is the one doing the requested job."""
    job = st.session_state.job
    return job is not None and job["worker"] is threading.current_thread()


def _settle_job() -> None:
    """At the start of a full run, retire a job whose run is gone.

    A job's worker is the thread that runs it. If the Stop button's rerun runs
    in that same thread (``runner.fastReruns`` off), the job is retired here.
    If the thread has ended without clearing the job, its run was stopped (the
    Stop button or the toolbar's Stop with fast reruns, a reconnect). If it is
    still alive in another run, it is finishing a request it was in when
    stopped — it dies at its next Streamlit call — so the job is kept and the
    controls stay locked until it does; otherwise Start could send the same,
    already paid, chunk a second time.
    """
    job = st.session_state.job
    if st.session_state.pop("stop_requested", False) and job is not None:
        worker = job["worker"]
        if worker is None or worker is threading.current_thread():
            # The Stop button: its click reran the script in the job's own
            # thread, which is here now, so the job is no longer running.
            st.session_state.job = None
            st.session_state.run_notices = _stopped_notice(job)
            return
    if job is None or job["worker"] is None or job["worker"].is_alive():
        return
    st.session_state.job = None
    st.session_state.run_notices = _stopped_notice(job)


@st.fragment(run_every=JOB_WATCHDOG_SECONDS)
def _job_watchdog() -> None:
    """Unlock the page once a stopped job's thread has really ended.

    Drawn only once a job has a worker thread (see :func:`_claim_job`). Its
    body runs inline when drawn
    (the worker is alive then, so it does nothing) and then every couple of
    seconds as a fragment rerun — but a fragment rerun waits while the full
    script is running, so those only happen once the job's run was stopped.
    When the worker thread has ended, a full rerun reports the stop (see
    :func:`_settle_job`) and unlocks the controls.
    """
    job = st.session_state.job
    if job is not None and job["worker"] is not None and not job["worker"].is_alive():
        st.rerun()


def _claim_job() -> None:
    """Make this run the owner of a newly requested job, from its first line.

    The owner used to be recorded only when the job started, at the end of the
    page. A Stop pressed while the page above it was still being drawn left a
    job with no owner: nothing ever unlocked the page, and the next rerun ran
    the stopped job. Owned from the start, a stopped run leaves a dead worker,
    which the watchdog and :func:`_settle_job` clean up.
    """
    job = st.session_state.job
    if job is None:
        return
    if job["worker"] is None:
        job["worker"] = threading.current_thread()
    _job_watchdog()


def _execute_job(area: Any | None, params: dict[str, Any] | None) -> None:
    """Run the requested job, then rerun so the controls come back.

    Called at the very end of the script, after the whole page — History
    included — has been drawn, so nothing is left stale while the job runs.

    Args:
        area: The container under the Start button, or ``None`` when the
            upload the job was for is gone.
        params: Keyword arguments for :func:`run_transcription`, read from the
            widgets this run drew, or ``None`` with ``area``.
    """
    job = st.session_state.job
    if job is None:
        return
    if job["worker"] is not threading.current_thread():
        # A stopped run's thread is still finishing its request; never start
        # the job a second time — wait for it instead.
        if area is not None:
            area.info("Stopping — waiting for the request in progress to finish…")
        return
    if area is None or params is None:
        # Nothing to run it on; do not leave every control disabled.
        st.session_state.job = None
        st.rerun()
    job["params"] = params
    with area, checkpoints.active_run():
        try:
            run_transcription(**params)
        except Exception as exc:
            # Anything unexpected still has to release the disabled controls.
            logger.exception("Run failed")
            st.session_state.run_notices = [("error", f"Unexpected error: {exc}")]
    if _advance_queue():
        # The rerun draws the page for the next upload — still locked —
        # prepares it, and runs its job at the end, as this one was run.
        st.rerun()
    st.session_state.run_notices = [
        *(st.session_state.run_notices or []),
        *_queue_notices(),
    ]
    st.session_state.job = None
    st.rerun()


def _advance_queue() -> bool:
    """After a run, note the upload it finished and ask for the next one waiting.

    Only a run that saved its row counts as finished: a failed, partial or
    keyless run leaves its file where it is, so the page shows what went wrong
    and Start takes that file again before the rest.

    Returns:
        True when another upload waits and its job has been requested.
    """
    if st.session_state.run_row_id is None:
        return False
    done: set[str] = st.session_state.queue_done or set()
    done.add(st.session_state.upload_id)
    st.session_state.queue_done = done
    if not st.session_state.queue_waiting:
        return False
    finished: list[str] = st.session_state.queue_finished or []
    finished.append(st.session_state.original_filename)
    st.session_state.queue_finished = finished
    st.session_state.job = {"params": None, "worker": None}
    return True


def _queue_notices() -> list[tuple[str, str]]:
    """Say where a queue of uploads stands when its run ends, or stops at a file.

    Returns:
        A note naming the files got through before this one (the tally is
        cleared with it), and one naming those still waiting — when there
        are any.
    """
    notices: list[tuple[str, str]] = []
    finished: list[str] = st.session_state.queue_finished or []
    if finished:
        st.session_state.queue_finished = None
        notices.append(
            (
                "info",
                "Transcribed before this file, one after another: "
                f"{', '.join(finished)} — each is in History.",
            )
        )
    waiting: list[str] = st.session_state.queue_waiting or []
    if waiting:
        notices.append(
            (
                "info",
                f"Still waiting: {', '.join(waiting)} — Start takes this file "
                "first, then those, one after another.",
            )
        )
    return notices


def _transcript_box(text: str, height: int) -> None:
    """Show a finished transcript: read-only, in a box that scrolls and copies.

    Not a ``st.text_area``: it took edits and dropped them without a word, as
    neither the downloads nor History read them back, and an edit is a widget
    change, which stops a running job.

    Args:
        text: The transcript.
        height: The box's height in pixels; a longer text scrolls in it.
    """
    st.code(text, language=None, wrap_lines=True, height=height)


def render_results() -> None:
    """Render the transcript and its download buttons from session state."""
    st.subheader(":material/description: Result")
    transcript_path: Path | None = st.session_state.transcript_path
    if not transcript_path or not transcript_path.exists():
        st.info("The transcript will appear here after you run a transcription.")
        return

    partial: str | None = st.session_state.partial
    if partial:
        st.warning(
            f"Partial transcript — {partial} parts done; the rest is marked "
            "⚠️ at the end. It is not saved to history until the run finishes."
        )
    elapsed: float | None = st.session_state.elapsed_seconds
    if elapsed is not None:
        st.caption(f":material/timer: Finished in {_format_length(elapsed)}")
    cost: dict[str, Any] | None = st.session_state.get("run_cost")
    if cost is not None:
        st.caption(_describe_cost(cost))
    title: str | None = st.session_state.get("run_title")
    if title:
        st.caption(f":material/label: AI title: {title}")

    _transcript_box(transcript_path.read_text(encoding="utf-8"), height=420)
    filename: str | None = st.session_state.original_filename
    stem = _download_stem(filename, title) if filename else transcript_path.stem
    srt_path: Path | None = st.session_state.srt_path
    with st.container(horizontal=True):
        st.download_button(
            label="Download transcript (.txt)",
            icon=":material/download:",
            key="result_dl_txt",
            data=transcript_path.read_bytes,
            file_name=f"{stem}.txt",
            mime="text/plain",
            on_click="ignore",
        )
        if srt_path and srt_path.exists():
            st.download_button(
                label="Download subtitles (.srt)",
                icon=":material/download:",
                key="result_dl_srt",
                data=srt_path.read_bytes,
                file_name=f"{stem}.srt",
                mime="text/plain",
                on_click="ignore",
            )


def _download_stem(filename: str, title: str | None) -> str:
    """Return the name, without extension, a transcript is downloaded under.

    Args:
        filename: The uploaded file's original name.
        title: The transcript's AI title, if it has one.

    Returns:
        Per the title mode, the title or ``file name - title``; otherwise
        ``transcript_<file name>``, as before titles existed.
    """
    stem = _safe_stem(filename)
    mode, _ = _title_preferences()
    return titles.display_name(stem, title, mode) or f"transcript_{stem}"


# Buttons tinted by what they do, picked by their keys (Streamlit gives each
# element a ``st-key-<key>`` class): the scopes, then the colour on the light
# theme and on the dark one. Downloads take the theme's accent (the dark
# theme's link colour, readable on its background); deletes a red.
_TINTED_BUTTONS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ('[class*="st-key-result_dl_"]', '[class*="st-key-hist_dl_"]'),
        "#2563eb",
        "#93c5fd",
    ),
    (
        (".st-key-clean_temp", ".st-key-clean_temp_yes", '[class*="st-key-hist_del_"]'),
        "#c92a2a",
        "#ff8a8a",
    ),
)


def _tinted_buttons_css() -> None:
    """Tint downloads in the accent colour and deletes in red, lightly.

    ``light-dark()`` follows the color scheme Streamlit sets for the chosen
    theme. Disabled buttons keep Streamlit's own grey.
    """
    rules = []
    for scopes, light, dark in _TINTED_BUTTONS:
        buttons = [f"{scope} button:not(:disabled)" for scope in scopes]
        pointed = [
            f"{button}:{state}"
            for button in buttons
            for state in ("hover", "focus-visible")
        ]
        rules.append(
            f"{', '.join(buttons)} {{ color: light-dark({light}, {dark}); "
            f"border-color: light-dark({light}59, {dark}66); "
            f"background-color: light-dark({light}0f, {dark}14); }}"
        )
        rules.append(
            f"{', '.join(pointed)} {{ border-color: light-dark({light}, {dark}); "
            f"background-color: light-dark({light}1f, {dark}29); }}"
        )
    st.markdown(f"<style>{' '.join(rules)}</style>", unsafe_allow_html=True)


# Counts the time left in a progress message down, once a second, in the
# browser: the server only speaks when a part comes back, which can be a minute
# apart. It reads the figure from the message itself, so a new estimate (up or
# down) is simply a new start, and a browser without the script still shows
# the estimate as written. Below ``__FLOOR__`` seconds it waits: the part is
# still out, and "0:00" would claim otherwise.
#
# The text Streamlit drew is never changed. Its markdown splits the message
# into several text nodes ("…about 0", ":25", " left"), and React leaves a node
# alone when its own copy says nothing changed, so a figure written into one
# would survive into the next message. The counted text is shown over the
# message instead (an attribute and ``::after``), and the message stays what
# the script reads.
_COUNTDOWN_SCRIPT = """
<style>
[data-time-left] { font-size: 0 !important; }
[data-time-left]::after {
  content: attr(data-time-left);
  font-size: var(--time-left-size);
}
</style>
<script>
(() => {
  if (window.v2tCountdown) return;
  window.v2tCountdown = true;
  const pattern = /__PATTERN__/;
  const floor = __FLOOR__;
  let shown = null, message = "", start = 0, began = 0;

  // The innermost element of an alert whose text holds the figure.
  const find = () => {
    for (const alert of document.querySelectorAll('[data-testid="stAlert"]')) {
      if (!pattern.test(alert.textContent)) continue;
      let inner = alert;
      for (;;) {
        const child = [...inner.children].find((c) => pattern.test(c.textContent));
        if (!child) return inner;
        inner = child;
      }
    }
    return null;
  };

  const tick = () => {
    const found = find();
    for (const old of document.querySelectorAll("[data-time-left]")) {
      if (old !== found) old.removeAttribute("data-time-left");
    }
    if (!found) { shown = null; return; }
    if (found !== shown || found.textContent !== message) {
      shown = found;
      message = found.textContent;
      start = pattern.exec(message)[1].split(":").reduce((sum, n) => sum * 60 + +n, 0);
      began = performance.now();
    }
    if (!found.hasAttribute("data-time-left")) {
      found.style.setProperty("--time-left-size", getComputedStyle(found).fontSize);
    }
    const passed = Math.floor((performance.now() - began) / 1000);
    const left = Math.max(Math.min(start, floor), start - passed);
    const two = (n) => String(n).padStart(2, "0");
    const hours = Math.floor(left / 3600);
    const minutes = Math.floor(left / 60) % 60;
    const clock = (hours ? hours + ":" + two(minutes) : minutes) + ":" + two(left % 60);
    const text = message.replace(pattern, (whole, was) => whole.replace(was, clock));
    if (found.getAttribute("data-time-left") !== text) {
      found.setAttribute("data-time-left", text);
    }
  };

  setInterval(tick, 250);
})();
</script>
"""


def _countdown_script() -> str:
    """Return the script that counts the time left down between two estimates.

    Returns:
        The HTML for ``st.html``, with the pattern and the floor from
        :mod:`config` filled in.
    """
    return _COUNTDOWN_SCRIPT.replace("__PATTERN__", REMAINING_PATTERN).replace(
        "__FLOOR__", str(REMAINING_ROUND_SECONDS)
    )


def _uploader_label_css() -> None:
    """Replace the uploader's long auto-generated format list with a short label."""
    st.markdown(
        """
        <style>
        [data-testid="stFileUploaderDropzoneInstructions"] span {
            visibility: hidden;
            position: relative;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span::after {
            visibility: visible;
            content: "Video or audio • Limit 2GB";
            position: absolute;
            left: 0;
            top: 0;
            white-space: nowrap;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_engine_options(disabled: bool) -> tuple[str, str]:
    """Offer the engine and its model.

    The choices that depend on them come after the on-screen option
    (:func:`render_output_options`).

    Args:
        disabled: True while a job runs.

    Returns:
        The provider and the model.
    """
    providers = PROVIDERS if LOCAL_AVAILABLE else [PROVIDER_OPENAI]
    provider = st.radio("Engine", providers, horizontal=True, disabled=disabled)

    if provider == PROVIDER_LOCAL:
        model = st.selectbox(
            "Local Whisper model",
            options=list(LOCAL_MODELS),
            index=list(LOCAL_MODELS).index(DEFAULT_LOCAL_MODEL),
            format_func=lambda name: f"{name} · {LOCAL_MODELS[name]}",
            disabled=disabled,
            help=(
                "Every option is OpenAI's open-source **Whisper**, run on this "
                "computer by faster-whisper; they differ in size. Bigger is more "
                "accurate but slower. Downloaded on first use; runs fully offline, "
                "no key, no cost."
            ),
        )
        return provider, model

    model = st.selectbox(
        "Transcription model",
        options=TRANSCRIPTION_MODELS,
        index=0,
        format_func=lambda name: f"{name} · {TRANSCRIPTION_MODEL_NOTES[name]}",
        disabled=disabled,
        help=(
            "**gpt-4o-transcribe** — newer (2025), more accurate and usually "
            "cheaper: billed per token, about $0.003–0.005 per minute of speech. "
            "Paragraphs get approximate (~M:SS) times.\n\n"
            "**whisper-1** — older (2023), a fixed $0.006 per minute; exact "
            "timestamps & subtitles (.srt)."
        ),
    )
    return provider, model


def render_output_options(
    provider: str, model: str, disabled: bool
) -> tuple[bool, str | None, bool]:
    """Offer subtitles or the local cross-check, then batched local decoding.

    Args:
        provider: The engine chosen.
        model: The model chosen.
        disabled: True while a job runs.

    Returns:
        Whether subtitles were requested, the local model to check an OpenAI
        transcript against (``None`` unless asked for), and whether the local
        pass is decoded in batches (offered only when one runs).
    """
    # Local models all return native timestamps.
    if provider == PROVIDER_LOCAL or model in TIMESTAMP_MODELS:
        with_timestamps = st.checkbox(
            "Include timestamps & generate subtitles (.srt)",
            value=False,
            disabled=disabled,
        )
        verify = None
    else:
        with_timestamps = False
        st.caption(
            "Exact timestamps & subtitles are available only with the whisper-1 model."
        )
        verify = _render_verify_option(disabled)
    runs_locally = provider == PROVIDER_LOCAL or verify is not None
    batched = _render_batched_option(disabled) if runs_locally else False
    return with_timestamps, verify, batched


def _render_batched_option(disabled: bool) -> bool:
    """Offer batched decoding for the local Whisper pass (off unless ticked).

    Args:
        disabled: True while a job runs.

    Returns:
        Whether the local pass is decoded in batches.
    """
    return st.checkbox(
        "Faster local Whisper (batched, about 1.5×)",
        value=False,
        disabled=disabled,
        help=(
            "Cuts the recording at pauses into pieces of up to 30 seconds and "
            f"has the local model write {LOCAL_BATCH_SIZE} of them at once. "
            "Measured on this computer with `base`: a 14-minute recording in "
            "37 seconds instead of 62, with every word kept. The catch: each "
            "piece is written without the text before it and without a second "
            "try, so a name can be spelled differently from piece to piece and "
            "a garbled piece stays garbled. Try it on a recording you know."
        ),
    )


def _render_verify_option(disabled: bool) -> str | None:
    """Offer a check of the OpenAI transcript against a local Whisper pass.

    Only when the offline backend is installed: the check runs the recording
    through a local model after the paid run, aligns the two texts, and gives
    the transcript the recording's own times and any speech the API answer
    lacked (see ``align``).

    Args:
        disabled: True while a job runs.

    Returns:
        The local model to check with, or ``None`` when the box is not ticked.
    """
    if not LOCAL_AVAILABLE:
        return None
    wanted = st.checkbox(
        "Verify with local Whisper",
        value=False,
        disabled=disabled,
        help=(
            "After the OpenAI run, the same audio is transcribed by a local "
            "Whisper model (free, on this computer) and the two texts are "
            "compared word by word. Paragraphs then carry the recording's own "
            "times, written (M:SS) instead of the estimated (~M:SS), and any "
            "stretch the OpenAI answer lacks is added from the local pass, "
            "marked 🧩. It takes time, not money: `small` ran at about 4× real "
            "time on a CPU (a 52-minute recording in about 13 minutes); `base` "
            "and `tiny` are faster, bigger models slower."
        ),
    )
    if not wanted:
        filler = runs.fill_model(LOCAL_AVAILABLE)
        if filler:
            st.caption(
                ":material/healing: A part that still comes back incomplete after "
                f"being sent again is filled by local Whisper ({filler}) — that "
                "part only, free, marked 🧩."
            )
        return None
    return st.selectbox(
        "Local Whisper model for the check",
        options=list(LOCAL_MODELS),
        index=list(LOCAL_MODELS).index(DEFAULT_VERIFY_MODEL),
        format_func=lambda name: f"{name} · {LOCAL_MODELS[name]}",
        disabled=disabled,
        key="verify_model",
    )


def render_resume_hint(
    provider: str, model: str, span: tuple[int, int] | None = None
) -> None:
    """Say so when an unfinished run of this recording can be continued.

    Args:
        provider: Selected engine.
        model: Selected model.
        span: The stretch of the recording chosen now, if not all of it: only
            an unfinished run of the same stretch can be continued.
    """
    audio_path: Path | None = st.session_state.audio_path
    if provider != PROVIDER_OPENAI or not audio_path or not audio_path.exists():
        return
    digest = _digest(audio_path)
    saved = transcribe.saved_chunk_count(digest, model, span)
    if saved:
        what = "this stretch of the recording" if span else "this recording"
        st.caption(
            f":material/restore: {saved} part(s) of an unfinished run of {what} "
            "are saved — Start sends only the rest."
        )
    elif span and transcribe.saved_parts_within(digest, model, span):
        # Saved for the whole recording or another stretch: reused only where
        # the part boundaries come out the same, which a run alone can tell.
        st.caption(
            ":material/restore: An unfinished run of this recording left saved "
            "parts — Start reuses those whose boundaries match this stretch and "
            "sends the rest."
        )


# What the uploader accepts, for its help.
_FORMATS_HELP = (
    "**Video**\n\n"
    "- Common: MKV, MP4, MOV, AVI, WebM, M4V\n"
    "- Legacy: WMV, FLV, MPEG, MPG\n"
    "- Mobile: 3GP\n"
    "- TV/streaming: TS, MTS, M2TS\n"
    "- Other: OGV, VOB\n\n"
    "**Audio**\n\n"
    "- MP3, WAV, M4A, AAC, FLAC, OGG, Opus, WMA, AIFF, AMR"
)
# What several uploads at once mean, for the same help.
_QUEUE_HELP = (
    "\n\n**Several files at once:** they are transcribed one after another, in "
    "the order listed, with the settings chosen once; each goes to History as "
    "it finishes."
)

# A chosen file: what identifies it, its name, a function that returns it on
# disk (saving an upload first), and its version on disk (a folder file only).
ChosenFile = tuple[str, str, Callable[[], Path], tuple[int, int] | None]
# Server addresses that only this computer can reach.
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def _local_files_allowed() -> bool:
    """Return True when the page may offer recordings from this computer's folders.

    Only while the app listens on this machine alone: started with
    ``--server.address=0.0.0.0`` (as in Docker), anyone who can open the page
    could browse the disk and transcribe what is on it with the owner's key.

    Returns:
        Whether ``ALLOW_LOCAL_FILES`` is on and the server is loopback-only.
    """
    address = st.get_option("server.address")
    return get_settings().allow_local_files and address in _LOOPBACK


def _queue_position(uploads: list[Any]) -> tuple[Any, list[Any]]:
    """Pick the upload the page works on, and those that wait after it.

    The first not yet transcribed in this session, in the uploader's order —
    a file added later joins the end. When every one is done, the last, so
    its result stays on the page.

    Args:
        uploads: What the uploader holds.

    Returns:
        The current upload, and the ones waiting their turn.
    """
    done: set[str] = st.session_state.queue_done or set()
    pending = [upload for upload in uploads if upload.file_id not in done]
    if not pending:
        return uploads[-1], []
    return pending[0], pending[1:]


def _render_queue(uploads: list[Any], current: Any, running: bool) -> None:
    """List several uploads with where each stands, under the uploader.

    Args:
        uploads: What the uploader holds, in its order.
        current: The one the page works on.
        running: True while a job runs — the current one is being transcribed.
    """
    if len(uploads) < 2:
        return
    done: set[str] = st.session_state.queue_done or set()
    finished = sum(upload.file_id in done for upload in uploads)
    st.markdown(f":material/playlist_play: **{finished} / {len(uploads)} done**")
    lines = []
    for upload in uploads:
        if upload.file_id in done:
            badge = ":green-badge[:material/check_circle: done]"
        elif upload.file_id == current.file_id and running:
            badge = ":yellow-badge[:material/progress_activity: transcribing]"
        elif upload.file_id == current.file_id:
            # The accent of the Start button that sends it.
            badge = ":primary-badge[:material/play_arrow: next]"
        else:
            badge = ":gray-badge[:material/schedule: waiting]"
        lines.append(f"- {badge} {upload.name}")
    st.markdown("\n".join(lines))
    st.caption(
        "Transcribed one after another, in this order, with the settings below; "
        "each goes to History as it finishes."
    )


def _queue_caption(place: tuple[int, int], waiting: list[str]) -> str:
    """Say which file of the queue the page is on, and what follows it.

    Args:
        place: The file's number in the queue and how many there are.
        waiting: The names of the uploads after this one.

    Returns:
        The caption under Start.
    """
    number, total = place
    text = f":material/playlist_play: **File {number} of {total}.**"
    if not waiting:
        return f"{text} The last one in the queue."
    return (
        f"{text} After this file: {', '.join(waiting)} — one after another, with "
        "the settings above, each saved to History as it finishes. The slider "
        "applies to this file only; the others are sent whole."
    )


def _choose_source(disabled: bool) -> ChosenFile | None:
    """Offer an upload, or a recording from a folder on this computer.

    Args:
        disabled: True while a job runs.

    Returns:
        The chosen file, or ``None`` while there is none.
    """
    local_files = _local_files_allowed()
    # Filled in below when several uploads wait their turn.
    st.session_state.queue_waiting = None
    st.session_state.queue_place = None
    source = SOURCE_UPLOAD
    if local_files:
        _preference("source")
        source = st.radio(
            "Source",
            options=list(SOURCES),
            format_func=SOURCES.get,
            key="source",
            on_change=_save_preference,
            args=("source",),
            horizontal=True,
            disabled=disabled,
            label_visibility="collapsed",
        )
    if source == SOURCE_FOLDER:
        return _choose_from_folder(disabled)
    # A Browse click that the switch to Upload overtook must not open the
    # window later, when the folder source is shown again.
    st.session_state.pop("pick_pending", None)

    help_text = _FORMATS_HELP + _QUEUE_HELP
    if local_files:
        help_text += (
            "\n\n**Large recordings:** choose *From a folder on this computer* "
            "instead. An upload is held in the app's memory while it arrives, and "
            "a big one fails when memory runs short."
        )
    uploads = st.file_uploader(
        "Choose video or audio files",
        type=VIDEO_FORMATS + AUDIO_FORMATS,
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_generation or 0}",
        disabled=disabled,
        help=help_text,
    )
    if not uploads:
        return None
    current, waiting = _queue_position(uploads)
    st.session_state.queue_waiting = [upload.name for upload in waiting]
    done: set[str] = st.session_state.queue_done or set()
    if len(uploads) >= 2 and current.file_id not in done:
        finished = sum(upload.file_id in done for upload in uploads)
        st.session_state.queue_place = (finished + 1, len(uploads))
    _render_queue(uploads, current, disabled)
    return (
        current.file_id,
        current.name,
        lambda: audio.save_uploaded_file(current),
        None,
    )


def _save_folder() -> None:
    """Keep the recordings folder for next time (the folder field's callback).

    A pasted path of one recording keeps its folder and chooses that file.
    """
    text = st.session_state.recordings_folder
    folder, recording = recordings.parse_location(text)
    if folder is not None:
        st.session_state.recordings_folder = text = str(folder)
    if folder is not None and recording is not None:
        st.session_state.folder_file = str(folder / recording.name)
    db.set_preference("recordings_folder", text)


def _request_pick() -> None:
    """Open the computer's file window on this click's run (the button callback).

    The window itself is opened while the page is drawn, under a spinner that
    says where to look: a callback has no place to show that.
    """
    st.session_state.pick_pending = True


def _pick_recording() -> None:
    """Let the owner choose a recording in the computer's own file window.

    The chosen file's folder becomes the recordings folder (kept for next
    time), and the file is chosen in the list. Called before the folder field
    is drawn, so both widgets can still be set.
    """
    start, _ = recordings.parse_location(st.session_state.recordings_folder)
    with st.spinner(
        "Choose the recording in the window that opened — it may be behind this "
        "browser window…"
    ):
        try:
            chosen = recordings.ask_for_recording(start)
        except AppError as exc:
            st.warning(str(exc))
            return
    if chosen is None:
        return  # cancelled
    if not recordings.is_media(chosen):
        st.warning(f"{chosen.name} is not a video or audio file the app can read.")
        return
    folder = str(chosen.parent)
    st.session_state.recordings_folder = folder
    st.session_state.folder_file = str(chosen.parent / chosen.name)
    db.set_preference("recordings_folder", folder)


def _forget_source() -> None:
    """Drop what was made from a recording that changed, so it is prepared again."""
    for key in _RUN_STATE_KEYS:
        st.session_state[key] = None
    st.session_state.upload_id = None


def _is_app_folder(folder: Path) -> bool:
    """Return True for the app's own working folders, or a folder inside them.

    Args:
        folder: A folder given as the recordings folder.

    Returns:
        Whether it is (in) ``temp/``, ``uploads/``, the history or the model
        folder — "Clean temporary files" would delete a recording picked there.
    """
    settings = get_settings()
    work = (
        settings.temp_dir,
        settings.upload_dir,
        settings.data_dir,
        settings.whisper_model_dir,
    )
    try:
        resolved = folder.resolve()
        return any(resolved.is_relative_to(path.resolve()) for path in work)
    except OSError:
        return False


def _list_folder(folder: Path) -> list[str] | None:
    """List a folder's recordings for the pick list, reporting what goes wrong.

    Args:
        folder: The recordings folder.

    Returns:
        The recordings' paths, newest first; ``None`` (with a warning drawn)
        when the folder cannot be used.
    """
    if _is_app_folder(folder):
        st.warning(
            "This is one of the app's own working folders — choose the folder your "
            "recordings are saved in."
        )
        return None
    try:
        return [str(path) for path in recordings.list_recordings(folder)]
    except OSError as exc:
        st.warning(f"This folder cannot be read: {exc.strerror or exc}")
        return None


def _recording_labels(files: list[str]) -> dict[str, str]:
    """Return each listed recording's entry: length (when known), name, date.

    The length leads because long recorder names (``2026-09-30 15-02-17 -
    daily ….mkv``) are cut off at the end of the list's width. Only the newest
    ``RECORDING_PROBE_LIMIT`` get one.

    Args:
        files: The recordings' paths, as listed.

    Returns:
        Each path's entry, e.g. ``47:12 · Call.mkv · 2026-09-29 16:05``.
    """
    paths = [Path(file) for file in files]
    with st.spinner("Reading how long each recording is…"):
        lengths = recordings.durations(paths[:RECORDING_PROBE_LIMIT])
    labels = {}
    for file, path in zip(files, paths, strict=True):
        seconds = lengths.get(path)
        entry = recordings.label(path)
        labels[file] = f"{_format_length(seconds)} · {entry}" if seconds else entry
    return labels


def _choose_from_folder(disabled: bool) -> ChosenFile | None:
    """Offer the recordings in a folder on this computer, newest first.

    The file is read where it lies: nothing passes through the browser or the
    app's memory, and nothing is copied into ``uploads/``. It is identified by
    its path; when it changes on disk afterwards (still being recorded), the
    page says so instead of silently dropping what was made from it.

    Args:
        disabled: True while a job runs.

    Returns:
        The chosen recording, or ``None`` while there is none.
    """
    _preference("recordings_folder")
    # Popped on every run, and the window is opened only while nothing runs: a
    # click that lands together with Start must not open it in the job's run.
    if st.session_state.pop("pick_pending", False) and not disabled:
        _pick_recording()
    # 5:3, not 2:1: "Browse…" with its icon wrapped onto two lines at 1320 px.
    field, browse = st.columns([5, 3], vertical_alignment="bottom")
    with field:
        st.text_input(
            "Recordings folder",
            key="recordings_folder",
            on_change=_save_folder,
            disabled=disabled,
            placeholder="e.g. C:\\Users\\you\\Videos",
            help=(
                "The folder your recordings are saved in (OBS, Teams, a phone's "
                "folder), as a full path — or use **Browse…** to find one "
                "recording in this computer's own file window. Pasting the path of "
                "one recording works too (Explorer: Shift + right-click it → "
                "*Copy as path*). Remembered for next time."
            ),
        )
    with browse:
        st.button(
            "Browse…",
            key="pick_file",
            icon=":material/folder_open:",
            on_click=_request_pick,
            disabled=disabled,
            width="stretch",
            help=(
                "Opens this computer's own window for choosing a file, in the last "
                "folder used. The recording is read from there, not uploaded."
            ),
        )
    text = st.session_state.recordings_folder
    folder, _ = recordings.parse_location(text)
    if folder is None:
        if text.strip():
            st.warning("There is no such folder on this computer (give its full path).")
        return None
    files = _list_folder(folder)
    if files is None:
        return None
    picked = st.session_state.get("folder_file")
    if picked not in files:
        # Nothing chosen yet (start empty rather than on the newest file, so
        # opening the page does not start an extraction), a path typed in
        # another letter case, or a file that is gone.
        found = recordings.find(files, picked) if picked else None
        if picked and found is None:
            st.session_state.folder_gone = Path(picked).name
        st.session_state.folder_file = found
    if not files:
        st.info("No video or audio files in this folder (subfolders are not listed).")
        return None
    labels = _recording_labels(files)
    picked = st.session_state.folder_file
    shown = st.session_state.get("folder_shown") or {}
    if picked is not None and shown.get(picked, labels[picked]) != labels[picked]:
        # The chosen recording's entry is not the text the browser was given:
        # its length appeared (or grew) since the list was drawn — also when
        # it was picked from that list. The browser holds the old text and
        # sends it back on the next click, where it matches no entry and the
        # choice is lost; setting the value again sends the new text.
        st.session_state.folder_file = picked
    chosen = st.selectbox(
        "Recording",
        options=files,
        key="folder_file",
        format_func=lambda path: labels.get(path, Path(path).name),
        placeholder="Choose a recording (newest first)",
        disabled=disabled,
    )
    st.session_state.folder_shown = labels
    if not chosen:
        gone = st.session_state.get("folder_gone")
        if gone:
            st.warning(f"{gone} is no longer in this folder — choose it again.")
        return None
    st.session_state.folder_gone = None
    path = Path(chosen)
    try:
        version = recordings.version(path)
    except OSError:
        st.warning("This recording can no longer be read.")
        return None
    source_id = f"folder:{chosen}"
    prepared = st.session_state.source_version
    if st.session_state.upload_id == source_id and prepared not in (None, version):
        st.warning(
            "This recording has changed on disk since it was prepared — it may "
            "still be being recorded. The audio and result below are from before."
        )
        st.button(
            "Load it again",
            icon=":material/refresh:",
            on_click=_forget_source,
            disabled=disabled,
        )
    st.caption(f"{recordings.summary(path)} · read from disk, not uploaded")
    return source_id, path.name, lambda: path, version


def render_transcribe_tab() -> tuple[Any | None, dict[str, Any] | None]:
    """Render the main transcription workflow: upload, prepare, transcribe.

    Each step is a bordered card — the recording, its audio, the transcription
    settings with Start and the run's progress — and the result is a card of
    its own on the right.

    Returns:
        The container under the Start button, where a requested job draws its
        progress, and the settings shown on the page (the job's parameters);
        both ``None`` when no file is ready.
    """
    _uploader_label_css()
    running = st.session_state.job is not None
    job_area = None
    params = None
    # 5:6, not 2:3: the source and the engine choices each fit on one line.
    left, right = st.columns([5, 6], gap="medium")

    with left:
        with st.container(border=True):
            st.subheader(":material/counter_1: Recording")
            chosen = _choose_source(running)

        if chosen:
            source_id, name, obtain, version = chosen
            _track_source(source_id, name, version)

            extension = Path(name).suffix.lower().lstrip(".")
            is_audio = extension in AUDIO_FORMATS
            source_type = "audio" if is_audio else "video"

            with st.container(border=True):
                st.subheader(":material/counter_2: Audio")
                prepare_audio(name, is_audio, obtain)

                audio_path: Path | None = st.session_state.audio_path
                span, stretch_ok = render_audio(
                    st.session_state.preview_path, audio_path, disabled=running
                )
                if not is_audio and audio_path and audio_path.exists():
                    st.download_button(
                        label="Download extracted audio (WAV)",
                        icon=":material/download:",
                        # Rarely needed: a link-like button, not a third box.
                        type="tertiary",
                        # A callable is read only on click, not on every rerun.
                        data=audio_path.read_bytes,
                        file_name=audio_path.name,
                        mime="audio/wav",
                        on_click="ignore",
                    )

            if st.session_state.audio_path:
                with st.container(border=True):
                    st.subheader(":material/counter_3: Transcription")
                    provider, model = render_engine_options(running)
                    # What is on screen first, then subtitles and the checks.
                    visual = render_visual_options(
                        source_type, disabled=running, span=span
                    )
                    with_timestamps, verify, batched = render_output_options(
                        provider, model, running
                    )
                    render_resume_hint(provider, model, span)
                    params = {
                        "provider": provider,
                        "model": model,
                        "with_timestamps": with_timestamps,
                        "source_type": source_type,
                        "visual": visual,
                        "span": span,
                        "verify": verify,
                        "batched": batched,
                    }

                    owns_job = _owns_job()
                    with st.container(horizontal=True):
                        st.button(
                            "Start Transcription",
                            type="primary",
                            icon=":material/play_arrow:",
                            disabled=running or not stretch_ok,
                            on_click=_request_job,
                        )
                        if owns_job:
                            # The one control left enabled during a run. Not while
                            # an earlier run's thread is still finishing (toolbar
                            # Stop): that one is already stopping.
                            st.button(
                                "Stop",
                                key="stop_job",
                                icon=":material/stop:",
                                on_click=_request_stop,
                                help=(
                                    "Stops after the part in progress: a part "
                                    "already sent to OpenAI is paid for either "
                                    "way, so it is finished and kept, and Start "
                                    "later sends only the rest."
                                ),
                            )
                    if owns_job:
                        st.caption(
                            ":material/stop: stops after the part in progress (it "
                            "is kept) — usually within a minute."
                        )
                    place = st.session_state.queue_place
                    if place:
                        waiting = st.session_state.queue_waiting or []
                        st.caption(_queue_caption(place, waiting))
                    job_area = st.container()
                    render_run_notices()

    with right, st.container(border=True):
        render_results()
    return job_area, params


def _history_cost(record: Any) -> str | None:
    """Phrase a history row's cost, keeping the estimate mark.

    Args:
        record: A row from :func:`db.list_transcriptions`.

    Returns:
        E.g. ``$0.07``, ``≈ $0.03`` or ``free (local)``; ``None`` for rows
        saved before costs were recorded.
    """
    if record["cost_usd"] is None:
        return None
    try:
        details = json.loads(record["usage_json"] or "{}")
    except ValueError:
        details = {}
    if (
        not record["cost_usd"]
        and details.get("provider") == PROVIDER_LOCAL
        and not details.get("estimated")
    ):
        return "free (local)"
    return usage.format_usd(record["cost_usd"], bool(details.get("estimated")))


def _history_checks(record: Any) -> tuple[str | None, str | None]:
    """Read from a history row what its run found out about its answers.

    Args:
        record: A row from :func:`db.list_transcriptions`.

    Returns:
        A warning naming the parts that may have lost speech (``None`` when
        none was flagged, or the row predates the records), and a note on the
        cross-check against a local pass, or on what local Whisper filled in
        (``None`` when there was neither).
    """
    try:
        details = json.loads(record["usage_json"] or "{}")
    except ValueError:
        return None, None
    transcription = details.get("transcription") or {}
    chunks = transcription.get("chunks") or []
    flagged = transcribe.describe_flagged(chunks)
    verified = transcription.get("verified")
    filled = transcription.get("filled")
    checked = None
    if verified and not verified.get("error"):
        checked = _describe_verified(verified)
    elif filled:
        checked = runs.describe_filled(filled, chunks)
    return flagged, checked


def _delete_entry(record_id: int) -> None:
    """Delete a history row and the parts kept for its run (a callback).

    Args:
        record_id: The transcription id.
    """
    st.session_state.delete_asked = None
    db.delete_transcription(record_id)
    checkpoints.discard_run(record_id)


def _request_retitle(record_id: int) -> None:
    """Ask for a History entry's title on the fragment's next run (a callback).

    The request itself is made while the list is drawn, under a spinner where
    the entry is: a callback has no place to show progress, and blocks the page
    without a sign. A click that arrives right after this entry's last title
    is taken as the second half of a double click and ignored — it would
    otherwise pay for a second title.

    Args:
        record_id: The transcription id.
    """
    done = st.session_state.get(f"hist_title_done_{record_id}")
    if done is not None and time.monotonic() - done < TITLE_REPEAT_GUARD_SECONDS:
        return
    st.session_state.hist_title_pending = record_id


def _retitle(record_id: int) -> None:
    """Ask for a new AI title for a saved transcript and store it with its cost.

    The request, its cost and the row are :func:`titles.title_saved`'s (a live
    transcript gets its title the same way when its session ends).

    Args:
        record_id: The transcription id.
    """
    api_key = resolve_openai_key()
    if db.get_transcription(record_id) is None or not api_key:
        return
    _, model = _title_preferences()
    title, problem = titles.title_saved(record_id, api_key, model)
    message = (
        ("warning", f"No new title: {problem}")
        if problem
        else ("success", f"New title: {title}")
    )
    st.session_state[f"hist_title_msg_{record_id}"] = message
    st.session_state[f"hist_title_done_{record_id}"] = time.monotonic()
    if not problem and st.session_state.get("run_row_id") == record_id:
        # The result on the Transcribe tab names its downloads after it too.
        st.session_state.run_title = title


def _render_retitle(record_id: int, has_title: bool) -> None:
    """Offer a (new) AI title for a History entry (its button only).

    Args:
        record_id: The transcription id.
        has_title: Whether the row already has a title.
    """
    _, model = _title_preferences()
    has_key = bool(resolve_openai_key())
    per_hour = titles.estimate_cost_per_hour(model)
    cost = ""
    if per_hour:
        cost = f" — about {usage.format_usd(per_hour)} per hour of recording"
    st.button(
        "New title" if has_title else "Make a title",
        key=f"hist_title_{record_id}",
        icon=":material/label:",
        on_click=_request_retitle,
        args=(record_id,),
        disabled=not has_key,
        help=(
            f"Sends this transcript to {model} for a title{cost}, added to this "
            "entry's cost. The model is set on the Settings tab."
            if has_key
            else "Needs an OpenAI API key (Settings tab or `.env`)."
        ),
    )


def _render_retitle_message(record_id: int) -> None:
    """Say how the last title request for a History entry went, if there was one.

    Drawn under the entry's row of buttons, not inside it. Kept while the entry
    stays open (a second click of a double click reruns the list and would
    otherwise wipe it); closing the entry clears it.

    Args:
        record_id: The transcription id.
    """
    message = st.session_state.get(f"hist_title_msg_{record_id}")
    if message:
        getattr(st, message[0])(message[1])


@st.fragment
def render_history_tab() -> None:
    """List past transcriptions stored in SQLite, with download/delete.

    A fragment, so opening an entry or deleting one reruns only this tab and
    waits for a running job instead of cancelling it. Entries are lazy: a
    transcript is read from the database only while its entry is open, instead
    of all of them on every click anywhere in the app.
    """
    st.subheader(":material/history: Transcription history")
    total = db.count_transcriptions()
    if not total:
        st.info("No transcriptions yet. Run one in the Transcribe tab.")
        return
    search_box, order_box = st.columns([3, 1], vertical_alignment="bottom")
    search = search_box.text_input(
        "Search",
        key="hist_search",
        icon=":material/search:",
        placeholder="Words from a name, a title or a transcript",
        help=(
            "Shows the entries that have every word you type, in any order "
            "and whatever its case: in the file name, the title, the model, "
            "the date (as it is written in the list) or the transcript itself."
        ),
    ).strip()
    order = order_box.selectbox("Sort by date", HISTORY_ORDERS, key="hist_order")
    records = db.list_transcriptions(search, oldest_first=order == HISTORY_OLDEST_FIRST)
    if search:
        st.caption(f"{len(records)} of {total} entries have what you look for.")
    if not records:
        return

    mode, _ = _title_preferences()
    pending = st.session_state.pop("hist_title_pending", None)
    # Entries to draw open whatever their state: Streamlit identifies an
    # expander by its label too, so a new title makes a new, closed widget.
    reopen: set[tuple[int, str]] = st.session_state.setdefault("hist_reopen", set())
    for record in records:
        if record["id"] == pending:
            with st.spinner("Writing a title…", show_time=True):
                _retitle(pending)
            record = db.get_transcription(pending) or record
        name = (
            titles.display_name(_safe_stem(record["filename"]), record["title"], mode)
            or record["filename"]
        )
        # Marks a transcript with timestamps (and subtitles). In the label, not
        # the expander's `icon=`, which would replace its open/close arrow.
        flag = ":material/timer: " if record["with_timestamps"] else ""
        label = f"{flag}{name} · {record['model']} · {record['created_at']}"
        if record["id"] == pending:
            reopen.add((pending, label))
        entry = st.expander(
            label,
            key=f"hist_{record['id']}",
            on_change="rerun",
            expanded=(record["id"], label) in reopen,
        )
        if not entry.open:
            st.session_state.pop(f"hist_title_msg_{record['id']}", None)
            continue
        with entry:
            meta_parts = [record["source_type"]]
            if name != record["filename"]:
                # The label shows the title; the file it came from stays findable.
                meta_parts.insert(0, record["filename"])
            if record["provider"]:
                meta_parts.append(record["provider"])
            if record["file_size_mb"]:
                meta_parts.append(f"{record['file_size_mb']} MB")
            if record["elapsed_seconds"]:
                meta_parts.append(f"took {_format_length(record['elapsed_seconds'])}")
            cost_text = _history_cost(record)
            if cost_text:
                meta_parts.append(cost_text)
            st.caption(" · ".join(meta_parts))
            flagged, checked = _history_checks(record)
            if flagged:
                st.warning(flagged)
            if checked:
                st.caption(f":material/fact_check: {checked}")

            full = db.get_transcription(record["id"])
            if full is None:
                # Another session deleted it between the list query and this
                # fetch; skip the row rather than blanking the whole tab.
                st.info("This entry was deleted in another session.")
                continue
            base_name = _download_stem(full["filename"], full["title"])

            _transcript_box(full["transcript"], height=200)
            with st.container(horizontal=True):
                st.download_button(
                    label="Download transcript (.txt)",
                    icon=":material/download:",
                    data=full["transcript"],
                    file_name=f"{base_name}.txt",
                    mime="text/plain",
                    key=f"hist_dl_txt_{record['id']}",
                    on_click="ignore",
                )
                if full["srt"]:
                    st.download_button(
                        label="Download subtitles (.srt)",
                        icon=":material/download:",
                        data=full["srt"],
                        file_name=f"{base_name}.srt",
                        mime="text/plain",
                        key=f"hist_dl_srt_{record['id']}",
                        on_click="ignore",
                    )
                if mode != TITLE_MODE_OFF:
                    _render_retitle(record["id"], has_title=bool(full["title"]))
                # In the row with the others, last (the owner, 2026-12-06:
                # side by side, not one under the other). It asks once before
                # it deletes, so a click that lands on it by mistake costs a
                # Cancel. A callback, not `if st.button(...)` + a
                # fragment-scoped rerun: the row is gone before the fragment
                # redraws, in any kind of run.
                asked = st.session_state.delete_asked == record["id"]
                if not asked:
                    st.button(
                        "Delete",
                        key=f"hist_del_{record['id']}",
                        icon=":material/delete:",
                        on_click=_set_asked,
                        args=("delete_asked", record["id"]),
                    )
            if mode != TITLE_MODE_OFF:
                _render_retitle_message(record["id"])
            if asked:
                _render_delete_question(record["id"])


def _render_delete_question(record_id: int) -> None:
    """Ask once before a History entry is deleted for good.

    Under the entry's row of buttons, Cancel first: the second click of a
    double click on Delete finds nothing where Delete was.

    Args:
        record_id: The transcription id.
    """
    st.warning(
        "Delete this transcript for good? It leaves History together with the "
        "parts kept for its run, and cannot be brought back.",
        icon=":material/delete_forever:",
    )
    with st.container(horizontal=True):
        st.button(
            "Cancel",
            key=f"hist_keep_{record_id}",
            on_click=_set_asked,
            args=("delete_asked", None),
        )
        st.button(
            "Yes, delete",
            key=f"hist_del_yes_{record_id}",
            icon=":material/delete:",
            on_click=_delete_entry,
            args=(record_id,),
        )


def _live_summary(status: dict[str, Any]) -> str:
    """Say in one line how long a live session is, what it sent and what it cost."""
    sent = (status.get("seconds_sent") or 0) / 60
    cost = usage.format_usd(status.get("cost_usd") or 0, estimated=True)
    return (
        f"{_format_length(status.get('seconds') or 0)} · "
        f"{sent:.1f} min of speech sent · {cost}"
    )


# The "Copy all" button over a live transcript. ``st.code`` has a copy button of
# its own, but it sits at the top of the text and scrolls away with it, and the
# box follows the newest text, so during a meeting it was out of reach unless
# one scrolled all the way up (the owner's first real session, 2026-12-05).
# This one stands outside the box. A component, because a Streamlit button
# cannot reach the clipboard; it gets the text from Python, not from the page.
_COPY_ALL_HTML = """
<button type="button" title="Copy the whole transcript as it stands now">
  <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"
       fill="none" stroke="currentColor" stroke-width="2"
       stroke-linecap="round" stroke-linejoin="round">
    <rect x="9" y="9" width="11" height="11" rx="2"></rect>
    <path d="M5 15V6a2 2 0 0 1 2-2h9"></path>
  </svg>
  <span aria-live="polite">Copy all</span>
</button>
"""
_COPY_ALL_CSS = """
button {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  min-height: 2.5rem;
  padding: 0.25rem 0.75rem;
  font: inherit;
  color: var(--st-text-color);
  background: var(--st-background-color);
  border: 1px solid var(--st-border-color);
  border-radius: var(--st-button-radius, 0.5rem);
  cursor: pointer;
}
button:hover {
  color: var(--st-primary-color);
  border-color: var(--st-primary-color);
}
button:focus-visible {
  outline: 2px solid var(--st-primary-color);
  outline-offset: 2px;
}
"""
_COPY_ALL_JS = """
function copyTheOldWay(text) {
  const area = document.createElement("textarea");
  area.value = text;
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  const done = document.execCommand("copy");
  area.remove();
  return done;
}

export default function (component) {
  const { data, parentElement } = component;
  const button = parentElement.querySelector("button");
  const label = parentElement.querySelector("span");
  // Called again each time the text grows: the click always copies the newest.
  button.onclick = async () => {
    let done = true;
    try {
      await navigator.clipboard.writeText(data);
    } catch (error) {
      done = copyTheOldWay(data);
    }
    label.textContent = done ? "Copied" : "Could not copy: select the text instead";
    clearTimeout(button.backToLabel);
    button.backToLabel = setTimeout(() => { label.textContent = "Copy all"; }, 2000);
  };
}
"""


def _copy_all_button(text: str) -> None:
    """Draw the button that copies ``text`` whole, wherever its box is scrolled to."""
    # Registered at each draw, not once at import: the registry belongs to the
    # running server (a test that imports this module starts another one), and
    # the same definition given again is neither an error nor a warning.
    button = st.components.v2.component(
        "live_copy_all", html=_COPY_ALL_HTML, css=_COPY_ALL_CSS, js=_COPY_ALL_JS
    )
    button(data=text, key="live_copy_all")


def _live_text_box(text: str, copy: bool = True) -> None:
    """Show a live transcript in a box that can be selected and copied whole.

    ``st.code`` on purpose: its text node is updated in place when the
    transcript grows, so a selection survives the redraw and widens with the
    new text (measured, PROJECT.md §3). "Copy all" stands over the box, so it
    is in reach wherever the box is scrolled to.

    Args:
        text: What to show.
        copy: Offer "Copy all" (not for a line that stands in for no text).
    """
    # Without the blank line the file ends with, which would be copied too.
    shown = text.rstrip()
    if copy:
        _copy_all_button(shown)
    with st.container(height=LIVE_PAGE_TEXT_HEIGHT, border=True, autoscroll=True):
        st.code(shown, language=None, wrap_lines=True)


def _live_choices(
    codes: list[str], pause: float | None, delay: str, who: str, names: int = 0
) -> str:
    """Say in one line what a live session starts, or started, with.

    Args:
        codes: The language codes; empty for any language.
        pause: Seconds of quiet that end a paragraph; ``None`` when not known
            (a session started by a version before the setting).
        delay: The model's delay.
        who: What to say about the labels for who speaks.
        names: How many names and terms the model is given; not said for
            none (a running session's status does not tell them).
    """
    parts = [f"Languages: {', '.join(codes) or 'any'}"]
    if pause:
        parts.append(f"a paragraph ends after {pause:g} s of quiet")
    parts += [f"the model's delay: {delay}", who]
    if names:
        parts.append("1 name or term" if names == 1 else f"{names} names and terms")
    return " · ".join(parts)


# The bars that show how loud each side is, while a session listens and while
# the sound is tested. A component, because a bar that Streamlit draws anew at
# every look jumps: this one keeps its bars and only moves them, so they glide.
_LEVEL_NAMES = {
    live.SIDE_SPEAKERS: "Speakers",
    live.SIDE_MICROPHONE: "Microphone",
    live.SIDE_RECORDING: "Recording",
}
_LEVELS_HTML = """
<div class="meter" role="group" aria-label="How loud each side is"></div>
"""
_LEVELS_CSS = """
.meter {
  display: grid;
  grid-template-columns: max-content minmax(4rem, 1fr) max-content;
  gap: 0.3rem 0.6rem;
  align-items: center;
  max-width: 30rem;
  font: inherit;
  font-size: 0.875rem;
  color: var(--st-text-color);
}
.track {
  height: 0.5rem;
  border-radius: 0.25rem;
  background: var(--st-secondary-background-color, rgba(128, 128, 128, 0.2));
  overflow: hidden;
}
.fill {
  height: 100%;
  width: 0;
  border-radius: 0.25rem;
  background: rgba(128, 128, 128, 0.6);
  transition: width 0.25s linear, background-color 0.25s linear;
}
.fill.loud {
  background: #2e9e5b;
}
.state {
  min-width: 3rem;
  opacity: 0.7;
}
.note {
  grid-column: 1 / -1;
  opacity: 0.8;
}
"""
_LEVELS_JS = """
export default function (component) {
  const { data, parentElement } = component;
  const meter = parentElement.querySelector(".meter");
  const bars = (data && data.bars) || [];
  const names = bars.map((bar) => bar.name).join("|");
  // Built once, then only moved: a bar that is made anew cannot glide.
  if (meter.dataset.names !== names) {
    meter.dataset.names = names;
    meter.replaceChildren();
    for (const bar of bars) {
      const name = document.createElement("span");
      name.textContent = bar.name;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      track.appendChild(fill);
      const state = document.createElement("span");
      state.className = "state";
      meter.append(name, track, state);
    }
    const note = document.createElement("div");
    note.className = "note";
    meter.appendChild(note);
  }
  const fills = meter.querySelectorAll(".fill");
  const states = meter.querySelectorAll(".state");
  bars.forEach((bar, index) => {
    fills[index].style.width = Math.round(bar.share * 100) + "%";
    fills[index].classList.toggle("loud", Boolean(bar.loud));
    states[index].textContent = bar.loud ? "sound" : "quiet";
  });
  const note = meter.querySelector(".note");
  note.textContent = (data && data.note) || "";
  note.hidden = !note.textContent;
}
"""


def _level_bars(levels: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Turn the levels a session or a sound check reports into bars to draw.

    Args:
        levels: Decibels below full scale by device (see ``live._levels``).

    Returns:
        One bar a device that was listened to: its ``name``, how much of it
        is filled (``share``, 0 to 1) and whether that counts as speech
        (``loud``).
    """
    levels = levels or {}
    return [
        {
            "name": name,
            "share": round(live.level_share(levels[side]), 2),
            "loud": live.level_loud(levels[side]),
        }
        for side, name in _LEVEL_NAMES.items()
        if side in levels
    ]


def _level_meter(levels: dict[str, Any] | None, key: str, note: str = "") -> None:
    """Draw how loud each side is, with a line under the bars if one is given.

    Args:
        levels: Decibels below full scale by device (see ``live._levels``).
        key: The component's key (the page draws one in two places).
        note: What to say under the bars.
    """
    # Registered at each draw, as the "Copy all" button is (see there).
    meter = st.components.v2.component(
        "live_levels", html=_LEVELS_HTML, css=_LEVELS_CSS, js=_LEVELS_JS
    )
    meter(data={"bars": _level_bars(levels), "note": note}, key=key)


def _live_pause_input(disabled: bool) -> None:
    """Offer the pause that ends a paragraph; kept, and taken by a running session.

    In the Live tab's Settings box, which is drawn whether a session runs or
    not: it is what is tuned from one session to the next, and while one
    listens.

    Args:
        disabled: Lock the field (a transcription is running on this page).
    """
    if "live_pause_box" not in st.session_state:
        st.session_state.live_pause_box = live.chosen_settings().paragraph_pause
    st.number_input(
        "A paragraph ends after a pause of (seconds)",
        min_value=LIVE_PARAGRAPH_PAUSE_MIN,
        max_value=LIVE_PARAGRAPH_PAUSE_MAX,
        step=LIVE_PARAGRAPH_PAUSE_STEP,
        format="%g",
        key="live_pause_box",
        on_change=_save_live_paragraph_pause,
        disabled=disabled,
        help=(
            "How long nobody has to speak for a paragraph to end. Raise it "
            "when sentences are cut into paragraphs of their own (a speaker "
            "who stops to think, dictating); lower it for short, quick "
            "exchanges. The words still appear as they are said: a longer "
            "pause only delays the moment a paragraph is final. A paragraph "
            "also ends where the other side takes over. Somebody who speaks "
            "on without such a pause gets a new paragraph at the end of a "
            f"sentence once one is {LIVE_PARAGRAPH_SOFT_SECONDS:g} seconds "
            "long. It can be changed while a session runs, and holds from "
            "the next pause on."
        ),
    )


# What the Live tab says when the small window could not be opened.
_LIVE_WINDOW_FAILED = (
    "The small window could not be opened. A session goes on without it; its "
    "text is on this tab."
)


def _show_live_window(session: int | None) -> None:
    """Bring the small window back on the screen (the button's callback).

    Args:
        session: The running session's process id, as its status says it;
            ``None`` while no session runs.
    """
    st.session_state.live_window_failed = not live_window.show(session)


@st.fragment(run_every=LIVE_PAGE_REFRESH_SECONDS)
def _live_running_view(disabled: bool = False) -> None:
    """Draw the session that is running, with its buttons; redraws itself meanwhile.

    The buttons are in here, in one row: Pause can also be pressed in the
    small window or by a command, and a button drawn outside would go on
    saying "Pause" over a session that is paused. There is no Mark here: it
    is in the small window, which is what is in sight during a call (the
    owner, 2026-12-06). The third button brings that window back when it
    was hidden or closed.

    Args:
        disabled: Lock the buttons (a transcription is running on this page).
    """
    if not live.is_running():
        # It ended by itself (its longest time, a failure): draw the tab anew.
        st.rerun()
    status = live.read_status() or {}
    # Seen running by this page: once it has ended, its text is shown open.
    st.session_state.live_watched = status.get("started_at")
    paused = live.pause_asked()
    with st.container(horizontal=True):
        stop = st.button(
            "Stop",
            type="primary",
            icon=":material/stop_circle:",
            key="live_stop",
            disabled=disabled,
        )
        if paused:
            st.button(
                "Resume",
                icon=":material/play_arrow:",
                key="live_resume",
                on_click=live.request_resume,
                disabled=disabled,
                help="Listen again.",
            )
        else:
            st.button(
                "Pause",
                icon=":material/pause:",
                key="live_pause",
                on_click=live.request_pause,
                disabled=disabled,
                help=(
                    "Hear nothing until Resume: for a break, or for a part of "
                    "the talk that is not to be written down. The session goes "
                    "on running and keeping time, and the transcript says "
                    "where it was paused. A pause counts as quiet: after the "
                    "quiet minutes set under Settings the session ends by itself."
                ),
            )
        # ✕ and the shortcut hide the small window, and whoever does not
        # remember the shortcut had no way back to it (the owner,
        # 2026-12-28: "I practically lose that window").
        st.button(
            "Show the small window",
            icon=":material/picture_in_picture:",
            key="live_show_window",
            on_click=_show_live_window,
            args=(status.get("pid"),),
            disabled=disabled,
            help=(
                "Brings the small window back on the screen: one that was "
                "hidden with ✕ or its shortcut is shown where it was, within "
                "a second; where there is none (closed, or switched off under "
                "Settings) one is opened for this session, which takes a few "
                "seconds."
            ),
        )
    if st.session_state.pop("live_window_failed", False):
        st.warning(_LIVE_WINDOW_FAILED, icon=":material/warning:")
    if stop:
        with st.spinner("Finishing the last words…"):
            st.session_state.live_still_finishing = not live.stop_and_wait()
        st.rerun()
    # The pause that ends a paragraph is changed in the Settings box above,
    # which stands over a running session too (since the evening of
    # 2026-12-06; it stood beside these lines before).
    said = st.container()
    if status.get("state") == live.STATE_STARTING:
        said.caption(":material/graphic_eq: Connecting to OpenAI…")
    else:
        doing = (
            ":material/pause_circle: Paused · started"
            if paused
            else ":material/graphic_eq: Listening since"
        )
        said.caption(
            f"{doing} {status.get('started_at', '…')} · {_live_summary(status)}"
        )
        if not paused and status.get("levels") is not None:
            # Whether both sides arrive, at a look: a session that listens to
            # the wrong device otherwise shows only as a transcript that
            # stays empty.
            with said:
                _level_meter(status["levels"], key="live_levels")
        marked = (
            "who speaks is marked" if status.get("who") else "who speaks is not marked"
        )
        started_with = _live_choices(
            status.get("languages") or [],
            status.get("paragraph_pause"),
            status.get("delay") or "?",
            marked,
        )
        said.caption(
            f"{started_with}. The pause can be changed under **Settings** above "
            "while it listens; the rest is what the session started with, and "
            "a change there holds from the next Start."
        )
    if paused:
        st.warning(
            "Paused: nothing is heard or transcribed until **Resume**.",
            icon=":material/pause_circle:",
        )
    if status.get("connected") is False and status.get("state") == live.STATE_RUNNING:
        st.warning(
            "The connection to OpenAI is away; it is being opened again. What "
            "is said meanwhile is not transcribed.",
            icon=":material/wifi_off:",
        )
    quiet = status.get("quiet_seconds") or 0
    limit = status.get("quiet_stop_minutes") or 0
    if limit and quiet >= 60:
        st.caption(
            f":material/hourglass_bottom: No speech for {int(quiet // 60)} min; "
            f"the session stops by itself after {limit:g}."
        )
    text = live.read_text(status.get("transcript"))
    _live_text_box(text or "Nothing has been said yet.", copy=bool(text.strip()))
    if status.get("tail"):
        # Words of the stretch still being spoken; they are not final yet.
        st.text(f"… {status['tail']}")


def _render_live_last(status: dict[str, Any], disabled: bool) -> None:
    """Show the session that ended last: how it ended, its transcript, its questions.

    Open when this page saw the session run (it has just ended, and its text
    is what one wants next). Otherwise one closed line: after the app or the
    page was opened anew, a meeting of an earlier day is not what the tab is
    for, and its text is in History anyway (the owner, 2026-12-06: "I start
    the app again and the previous recording is still there").

    Args:
        status: The session's last status.
        disabled: Lock the question box (a transcription is running).
    """
    state = status.get("state")
    ended = {
        live.STATE_DONE: "finished",
        live.STATE_STOPPED: "stopped",
        live.STATE_FAILED: "failed",
    }.get(state, "ended without saying how")
    started = status.get("started_at")
    label = (
        f"**The last session** · started {started or '?'} · {ended} · "
        f"{_live_summary(status)}"
    )
    watched = bool(started) and st.session_state.get("live_watched") == started
    with st.expander(label, expanded=watched):
        if status.get("message"):
            (st.error if state == live.STATE_FAILED else st.caption)(status["message"])
        text = live.read_text(status.get("transcript"))
        if not text:
            st.caption(
                f"Its transcript is no longer at `{status['transcript']}`."
                if status.get("transcript")
                else "Nothing was said in it."
            )
            return
        _live_text_box(text)
        st.download_button(
            "Download .txt",
            data=text,
            file_name=Path(status["transcript"]).name,
            mime="text/plain",
            icon=":material/download:",
            key="live_download",
        )
        st.caption(f"The file: `{status['transcript']}`")
        _render_live_questions(status.get("transcript") or None, disabled)


def _render_live_check(heard: dict[str, Any], microphone: bool) -> None:
    """Say what a test of the sound found: each device, and what to do about it.

    Args:
        heard: The answer of :func:`live.check_answer`.
        microphone: The microphone was to be listened to as well.
    """
    if heard.get("status") != "checked":
        st.error(heard.get("message") or "The sound could not be tested.")
        return
    speakers, own = heard.get("speakers") or {}, heard.get("microphone")
    # A line a device, what was heard first, each in its own colour: one
    # yellow box that began with the silent speakers read as "the test does
    # not work" to the owner, who had spoken and been heard (2026-12-06).
    boxes = {
        live.CHECK_OK: (st.success, ":material/check_circle:"),
        live.CHECK_NOTE: (st.info, ":material/info:"),
        live.CHECK_PROBLEM: (st.warning, ":material/warning:"),
    }
    for part in heard.get("parts") or []:
        box, icon = boxes.get(part.get("level"), boxes[live.CHECK_NOTE])
        box(part.get("message") or "", icon=icon)
    levels = []
    for label, side in (("Speakers", speakers), ("Microphone", own)):
        if not side:
            continue
        peak = side.get("peak_dbfs")
        loudest = (
            "no signal at all" if peak is None else f"{peak:g} dBFS at its loudest"
        )
        levels.append(f"{label}: {side.get('loud_seconds', 0):g} s of sound, {loudest}")
    st.caption(" · ".join(levels))


def _live_check_view() -> None:
    """Show the sound test while it listens: the two levels, and the seconds left.

    Drawn as a part that redraws itself every
    :data:`config.LIVE_CHECK_REFRESH_SECONDS`, so that the bars move with the
    voice and the seconds count down (one answer after five silent seconds
    read as "the test does not work"; the owner, 2026-12-06). Once the check
    has its answer the tab is drawn anew, with the answer in the bars' place.
    """
    microphone = st.session_state.get("live_checking")
    if microphone is None:
        return
    answer = live.check_answer()
    if answer:
        st.session_state.live_sound = (answer, microphone)
        st.session_state.live_checking = None
        st.rerun()
    progress = live.read_check() or {}
    left = progress.get("left")
    # Before the first sound has come the check is still opening the devices
    # (about two seconds): what is said then is not heard, so it is not asked
    # for yet.
    note = "Opening the speakers and the microphone…"
    if left is not None:
        note = f"Listening: play something, and say something… {ceil(left)} s"
    _level_meter(progress.get("levels"), key="live_check_levels", note=note)


def _render_live_start(disabled: bool) -> None:
    """Draw the options of a new live session, its Start button and the sound test."""
    key = resolve_openai_key()
    with st.container(border=True):
        # One short line (the owner, 2026-12-06 evening: the three sentences
        # before were "too much").
        st.markdown(
            "Writes down a call as it happens, from the speakers and the microphone."
        )
        # Everything a session starts with is in the Settings box above, the
        # pause and the microphone included; drawn before this form in the
        # same run, so what it holds now is what Start takes.
        languages, delay, who = _live_settings()
        codes, unknown = _language_codes(languages)
        chosen = live.chosen_settings()
        microphone = bool(st.session_state.get("live_microphone", True))
        pause = st.session_state.get("live_pause_box", chosen.paragraph_pause)
        if who and microphone:
            marked = "who speaks is marked (Me / Them)"
        elif who:
            marked = "who speaks is not marked without the microphone"
        else:
            marked = "who speaks is not marked"
        choices = _live_choices(codes, pause, delay, marked, len(chosen.keywords))
        st.caption(f"{choices}. To change these, open **Settings** above.")
        ends = (
            f"It stops by itself after {chosen.quiet_stop_minutes:g} minutes "
            "without speech"
            if chosen.quiet_stop_minutes
            else "It does not stop by itself when the meeting is over"
        )
        hourly = usage.format_usd(LIVE_PRICE_PER_MINUTE * 60, estimated=True)
        st.caption(
            f"{hourly} per hour of speech (OpenAI's live model); silence is not "
            f"sent and costs nothing. {ends}. Tell the people in the call that "
            "it is being transcribed."
        )
        if not key:
            st.warning(
                "The live transcript needs an OpenAI API key: add it on the "
                "Settings tab, or set `OPENAI_API_KEY` in a `.env` file."
            )
        # A test that is listening: neither button until it has its answer.
        checking = st.session_state.get("live_checking") is not None
        with st.container(horizontal=True):
            started = st.button(
                "Start",
                type="primary",
                icon=":material/graphic_eq:",
                key="live_start",
                disabled=disabled or not key or checking,
            )
            tested = st.button(
                "Test the sound",
                icon=":material/volume_up:",
                key="live_check",
                disabled=disabled or checking,
                help=(
                    f"Listens for {LIVE_CHECK_SECONDS:g} seconds and says whether "
                    "the speakers' sound and the microphone arrive: let the call "
                    "or a video play and say something meanwhile, and watch the "
                    "two bars. Nothing is sent anywhere, and it needs no key. A "
                    "session that runs shows the same bars."
                ),
            )
            # The window that stands with the app, for whoever hid or closed
            # it: Start is in it too.
            st.button(
                "Show the small window",
                icon=":material/picture_in_picture:",
                key="live_show_window_idle",
                on_click=_show_live_window,
                args=(None,),
                disabled=disabled,
                help=(
                    "Brings the small window on the screen: the short row "
                    "with **Start** that stands with the app. One that was "
                    "hidden with ✕ or its shortcut is shown where it was, "
                    "within a second; one that was closed is opened again, "
                    "which takes a few seconds."
                ),
            )
        if st.session_state.pop("live_window_failed", False):
            st.warning(_LIVE_WINDOW_FAILED, icon=":material/warning:")
        if tested:
            problem = live.start_check(microphone)
            if problem:
                failed = {"status": live.STATE_FAILED, "message": problem}
                st.session_state.live_sound = (failed, microphone)
            else:
                # What was asked of the check: the answer is read against it.
                st.session_state.live_checking = microphone
                st.rerun()
        if checking:
            st.fragment(_live_check_view, run_every=LIVE_CHECK_REFRESH_SECONDS)()
        elif st.session_state.get("live_sound"):
            # Kept, so that the answer is still there after the next click.
            _render_live_check(*st.session_state.live_sound)
    if not started:
        return
    st.session_state.live_sound = None
    if unknown:
        st.error(
            f"The live model does not take {', '.join(unknown)}: correct "
            "**Languages of the meetings** under **Settings** above. It "
            f"takes: {', '.join(LIVE_LANGUAGES)}."
        )
        return
    with st.spinner("Starting to listen…"):
        problem = live.start_process(
            key,
            tuple(codes),
            # What the Settings box keeps; until it is changed, `.env`'s.
            chosen.keywords,
            microphone,
            delay,
            who,
            chosen.quiet_stop_minutes,
            chosen.window,
            chosen.paragraph_pause,
        )
    if problem:
        st.error(problem)
        return
    # Started from this page: its text is shown open once it has ended, also
    # when it ends before the page has drawn it running.
    st.session_state.live_watched = (live.read_status() or {}).get("started_at")
    st.rerun()


def _render_live_questions(transcript: str | None, disabled: bool) -> None:
    """Draw the questions about a live transcript and their answers.

    Nothing is sent until a question is asked; each answer comes from a chat
    model that is given the transcript as it stands at that moment.

    Args:
        transcript: The file of the session the questions are about.
        disabled: Lock the question box (a transcription is running).
    """
    if "live_chat" not in st.session_state:
        st.session_state.live_chat = []
        st.session_state.live_chat_cost = 0.0
    if not transcript:
        # No session to ask about just now (none yet, or one that said
        # nothing). What was asked about the one before is kept: a status
        # that could not be read for a moment must not wipe paid answers.
        return
    if st.session_state.get("live_chat_for") != transcript:
        # Another session: its questions start empty.
        st.session_state.live_chat_for = transcript
        st.session_state.live_chat = []
        st.session_state.live_chat_cost = 0.0
    key = resolve_openai_key()
    st.markdown("**Ask about the meeting so far**")
    model = st.selectbox(
        "Answers from",
        ANSWER_MODELS,
        key="live_answer_model",
        disabled=disabled,
        help="The model reads the transcript as it stands when you ask.",
    )
    chat: list[dict[str, str]] = st.session_state.live_chat
    for message in chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input(
        "What did they just ask? What was agreed about the price?",
        key="live_question",
        disabled=disabled or not key,
    )
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            said = live.read_text(transcript)
            if not said.strip():
                # Nothing to answer from: no request is paid for.
                st.info("Nothing has been said yet; ask again when there is text.")
            else:
                _answer_live_question(said, question, key, model, chat)
    if st.session_state.live_chat_cost:
        spent = usage.format_usd(st.session_state.live_chat_cost)
        st.caption(f"Answers so far: {spent}")


def _answer_live_question(
    said: str, question: str, key: str, model: str, chat: list[dict[str, str]]
) -> None:
    """Ask the model one question about a live transcript and show its answer.

    The answer and its cost are put into the session state before anything
    is drawn: a click on the page while the answer was on its way stops this
    script at its next drawing call, and a paid answer must not be lost to it.

    Args:
        said: The transcript as it stands.
        question: What the user asked.
        key: The OpenAI key.
        model: The chat model chosen.
        chat: The session's questions and answers so far; extended in place.
    """
    reply = problem = ""
    try:
        with st.spinner("Reading the transcript…"):
            reply, record = ask.answer(said, question, key, model, list(chat))
            chat += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply},
            ]
            st.session_state.live_chat_cost += record.get("cost_usd") or 0.0
    except AppError as exc:
        record = getattr(exc, "usage_record", None) or {}
        st.session_state.live_chat_cost += record.get("cost_usd") or 0.0
        problem = str(exc)
    if problem:
        st.error(problem)
    else:
        st.markdown(reply)


def render_live_tab(disabled: bool = False) -> None:
    """Render the Live tab: a transcript that grows while a meeting runs.

    The session itself is another process (:func:`live.start_process`), so it
    goes on through reruns of this page, a closed tab, and a transcription
    running in the other tab; this tab only shows its file and its status.

    Args:
        disabled: Lock the controls (a transcription is running on this page).
    """
    st.subheader(":material/graphic_eq: Live transcript")
    # A widget that is not drawn in a run loses its state, and this tab draws
    # either the start form or the running session, and reruns from its middle
    # after Start and Stop: without this, Stop reset the chosen answer model
    # and the languages typed into the form. Assigning a key to itself keeps it.
    # Before any of them is drawn: a key cannot be assigned after its widget.
    for name in _LIVE_WIDGET_KEYS:
        if name in st.session_state:
            st.session_state[name] = st.session_state[name]
    # The live transcript's settings, closed until opened, and first, in the
    # same place whether a session runs or not: drawn before anything on the
    # tab can start the page anew (Start, Stop, the sound test), so they are
    # drawn in every run. Given a key, the box stays open or closed through
    # the reruns.
    with st.expander("Settings", icon=":material/tune:", key="live_settings"):
        render_live_settings(disabled)
    if st.session_state.pop("live_still_finishing", False):
        st.info("The session is still finishing its last words; the page follows it.")
    status = live.read_status()
    if live.is_running():
        _live_running_view(disabled)
        _render_live_questions((status or {}).get("transcript") or None, disabled)
    else:
        _render_live_start(disabled)
        if status:
            _render_live_last(status, disabled)
        else:
            # Keeps the questions' state in step when there is no session.
            _render_live_questions(None, disabled)


def init_session_state() -> None:
    """Initialise the session-state keys used across reruns."""
    for key in _SESSION_KEYS:
        if key not in st.session_state:
            st.session_state[key] = None


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="Video & Audio Transcription",
        # The picture of the desktop shortcut, so the browser's tab and the
        # shortcut are one sign (a copy without the picture keeps the emoji).
        page_icon=str(APP_ICON_PATH) if APP_ICON_PATH.is_file() else "📝",
        layout="wide",
    )

    get_settings()  # load settings and create working dirs (API key is optional)
    # Every run leaves one line per part in data/logs/app.log; the console
    # shows the same lines but keeps nothing once it is closed.
    enable_file_log()
    db.init_db()
    init_session_state()
    # The small window with Start comes up with the app (once a process).
    _live_window_with_the_app()
    if "checkpoints_pruned" not in st.session_state:
        # Saved parts of abandoned runs hold transcript text; do not keep them
        # forever just because nobody pressed "Clean temporary files".
        checkpoints.prune(CHECKPOINT_MAX_AGE_DAYS)
        checkpoints.prune_scratch(SCRATCH_MAX_AGE_HOURS)
        # Uploads, extracted WAVs and player MP3s (not transcripts): each page
        # opened clears those a day old, so they no longer pile up for weeks.
        checkpoints.prune_working_copies(WORKING_COPY_MAX_AGE_HOURS)
        st.session_state.checkpoints_pruned = True
    _settle_job()
    _claim_job()
    running = st.session_state.job is not None
    _tinted_buttons_css()
    st.html(_countdown_script(), unsafe_allow_javascript=True)

    st.title("Video & Audio Transcription")
    st.caption(
        "Transcribe video or audio — OpenAI API or a local offline Whisper model"
    )
    missing = audio.missing_tools()
    if missing:
        # Without ffmpeg every recording fails with a bare "[WinError 2]", which
        # reads as a missing file; say what is missing before anything is tried.
        st.error(audio.missing_tools_message(missing))

    # The two tabs that make a transcript stand together, then History, where
    # both end up, and Settings last: what is set once and then left alone
    # (the owner, 2026-12-06; there is no sidebar any more). A live transcript
    # listens to the sound of the computer the app runs on and spends its key:
    # like the folder source, it is offered only where the page can be opened
    # from that computer alone.
    live_offered = _local_files_allowed()
    labels = [":material/mic: Transcribe"]
    if live_offered:
        labels.append(":material/graphic_eq: Live")
    labels += [":material/history: History", ":material/settings: Settings"]
    tab_transcribe, *live_tabs, tab_history, tab_settings = st.tabs(labels)
    # Filled first, though it is shown last, as the sidebar was: its widgets
    # are then drawn in every run, also in one that starts anew from the
    # middle of another tab (Start on the Live tab). A widget that is not
    # drawn in a run loses what was typed into it, and a key typed for this
    # session is kept nowhere else.
    with tab_settings:
        working_files = render_settings_tab(disabled=running)
    with tab_transcribe:
        job_area, params = render_transcribe_tab()
    for tab_live in live_tabs:
        with tab_live:
            render_live_tab(disabled=running)
    with tab_history:
        render_history_tab()
    # Last, so the size includes what this run prepared.
    with working_files:
        render_working_files(disabled=running)

    st.divider()
    st.caption("Made with ❤️ by Marko A")
    _execute_job(job_area, params)


if __name__ == "__main__":
    main()
