"""SQLite persistence layer for transcription history and preferences.

Uses the stdlib ``sqlite3`` module with short-lived connections (one per
operation), which is safe for Streamlit's rerun model. The database lives in the
configured ``data_dir`` and survives the app's "Clean temporary files" action
(which only clears ``temp/`` and ``uploads/``).
"""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from config import PREFERENCE_OFF, PREFERENCE_ON, get_settings
from exceptions import BackupError

_DB_FILENAME = "transcriptions.db"


def _db_path() -> Path:
    """Return the path to the SQLite database file."""
    return get_settings().data_dir / _DB_FILENAME


def _connect() -> sqlite3.Connection:
    """Open a SQLite connection with pragmas tuned for the Streamlit model.

    Returns:
        A connection with ``Row`` row factory and WAL/timeout/foreign-key pragmas.
    """
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """Create the data directory and the database tables if needed."""
    with closing(_connect()) as conn, conn:
        # Settings the owner chooses once on the Settings tab (the AI title mode and
        # model). Kept here rather than in .env so the page can change them, and
        # here rather than in a new file so they live, and are backed up, with
        # the history they apply to.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS preferences (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transcriptions (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                filename         TEXT NOT NULL,
                source_type      TEXT NOT NULL,
                model            TEXT NOT NULL,
                provider         TEXT,
                with_timestamps  INTEGER NOT NULL,
                transcript       TEXT NOT NULL,
                srt              TEXT,
                audio_path       TEXT,
                file_size_mb     REAL,
                duration_minutes REAL,
                elapsed_seconds  REAL,
                cost_usd         REAL,
                usage_json       TEXT,
                title            TEXT,
                created_at       TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            )
            """
        )
        # Add columns introduced after a database may already have been created.
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(transcriptions)")}
        for name, column_type in (
            ("provider", "TEXT"),
            ("elapsed_seconds", "REAL"),
            ("cost_usd", "REAL"),
            ("usage_json", "TEXT"),
            ("title", "TEXT"),
        ):
            if name not in columns:
                # Both values are literals from the tuple above, never user input.
                conn.execute(
                    f"ALTER TABLE transcriptions ADD COLUMN {name} {column_type}"
                )


def add_transcription(
    filename: str,
    source_type: str,
    model: str,
    with_timestamps: bool,
    transcript: str,
    srt: str | None = None,
    audio_path: str | None = None,
    file_size_mb: float | None = None,
    duration_minutes: float | None = None,
    provider: str | None = None,
    elapsed_seconds: float | None = None,
    cost_usd: float | None = None,
    usage_json: str | None = None,
    title: str | None = None,
) -> int:
    """Insert a transcription record.

    Args:
        filename: Original uploaded file name.
        source_type: Either ``"audio"`` or ``"video"``.
        model: Transcription model used.
        with_timestamps: Whether timestamps/subtitles were generated.
        transcript: The full transcript text.
        srt: Optional SRT subtitle text.
        audio_path: Optional best-effort path to the source audio.
        file_size_mb: Optional audio size in megabytes.
        duration_minutes: Optional audio duration in minutes.
        provider: Engine used ("OpenAI API" or "Local (offline)").
        elapsed_seconds: Optional wall-clock time the run took.
        cost_usd: Optional cost of the run's OpenAI requests, in USD.
        usage_json: Optional JSON with the tokens and requests behind the cost.
        title: Optional AI title of the transcript (shown per the title mode).

    Returns:
        The id of the newly inserted row.
    """
    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            """
            INSERT INTO transcriptions (
                filename, source_type, model, provider, with_timestamps,
                transcript, srt, audio_path, file_size_mb, duration_minutes,
                elapsed_seconds, cost_usd, usage_json, title
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                source_type,
                model,
                provider,
                int(with_timestamps),
                transcript,
                srt,
                audio_path,
                file_size_mb,
                duration_minutes,
                elapsed_seconds,
                cost_usd,
                usage_json,
                title,
            ),
        )
        return cursor.lastrowid


def list_transcriptions(
    search: str = "", oldest_first: bool = False
) -> list[sqlite3.Row]:
    """Return lightweight rows (no large text fields), newest first.

    Args:
        search: Words to look for, in any order and whatever their case: a
            row is returned when each of them is somewhere in its file name,
            title, model, date or transcript. Empty: every row.
        oldest_first: Order by ``created_at`` ascending instead.

    Returns:
        Rows with metadata columns, ordered by ``created_at`` descending
        unless ``oldest_first``.
    """
    words = [word.casefold() for word in search.split()]

    def has_all(text: str) -> bool:
        # In Python: SQLite's own lower() and LIKE fold only a to z, so "č"
        # would not find "Č", nor Cyrillic its capitals.
        folded = text.casefold()
        return all(word in folded for word in words)

    with closing(_connect()) as conn:
        conn.create_function("has_all", 1, has_all)
        rows = conn.execute(
            """
            SELECT id, filename, source_type, model, provider, with_timestamps,
                   file_size_mb, duration_minutes, elapsed_seconds, cost_usd,
                   usage_json, title, created_at
            FROM transcriptions
            WHERE NOT ? OR has_all(
                filename || ' ' || coalesce(title, '') || ' ' || model || ' '
                || created_at || ' ' || transcript
            )
            ORDER BY created_at DESC, id DESC
            """,
            (bool(words),),
        ).fetchall()
    return rows[::-1] if oldest_first else rows


def count_transcriptions() -> int:
    """Return how many transcriptions the history holds."""
    with closing(_connect()) as conn:
        return conn.execute("SELECT COUNT(*) FROM transcriptions").fetchone()[0]


def get_transcription(record_id: int) -> sqlite3.Row | None:
    """Return the full record for a given id.

    Args:
        record_id: The transcription id.

    Returns:
        The full row, or ``None`` if no record matches.
    """
    with closing(_connect()) as conn:
        return conn.execute(
            "SELECT * FROM transcriptions WHERE id = ?", (record_id,)
        ).fetchone()


def transcriptions_named(filename: str) -> list[sqlite3.Row]:
    """Return the rows of one recording name, newest first.

    Args:
        filename: The recording's name exactly as History stores it.

    Returns:
        Rows with ``id``, ``filename``, ``audio_path``, ``title`` and
        ``created_at`` (several when the recording was transcribed again).
    """
    with closing(_connect()) as conn:
        return conn.execute(
            """
            SELECT id, filename, audio_path, title, created_at
            FROM transcriptions
            WHERE filename = ?
            ORDER BY created_at DESC, id DESC
            """,
            (filename,),
        ).fetchall()


def rename_transcriptions(changes: list[tuple[int, str, str | None]]) -> None:
    """Give rows a recording's new name, all of them or none.

    Args:
        changes: ``(id, filename, audio_path)`` per row; ``audio_path`` is the
            row's value after the change (the same as before when it did not
            point at the renamed file).
    """
    with closing(_connect()) as conn, conn:
        conn.executemany(
            "UPDATE transcriptions SET filename = ?, audio_path = ? WHERE id = ?",
            [
                (filename, audio_path, record_id)
                for record_id, filename, audio_path in changes
            ],
        )


def get_preferences() -> dict[str, str]:
    """Return every stored preference.

    Returns:
        A mapping of preference names to their values (empty when none is set).
    """
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT key, value FROM preferences").fetchall()
    return {row["key"]: row["value"] for row in rows}


def preference_on(key: str, default: bool) -> bool:
    """Return a switch as it was chosen in Settings on the page.

    Args:
        key: Preference name.
        default: What holds while nothing is chosen there (what ``.env`` says).

    Returns:
        The stored choice; ``default`` when there is none, or when the
        database cannot be read (a pipeline run before any page or command
        made its tables).
    """
    try:
        value = get_preferences().get(key)
    except sqlite3.Error:
        return default
    return {PREFERENCE_ON: True, PREFERENCE_OFF: False}.get(value or "", default)


def set_preference(key: str, value: str) -> None:
    """Store one preference, replacing its previous value.

    Args:
        key: Preference name.
        value: Its new value.
    """
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO preferences (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def set_title(
    record_id: int,
    title: str | None,
    cost_usd: float | None,
    usage_json: str | None,
) -> None:
    """Store a transcription's AI title and its cost with the new title's request.

    Args:
        record_id: The transcription id.
        title: The AI title.
        cost_usd: The row's cost, now including the title request.
        usage_json: The row's usage details, likewise.
    """
    with closing(_connect()) as conn, conn:
        conn.execute(
            "UPDATE transcriptions SET title = ?, cost_usd = ?, usage_json = ? "
            "WHERE id = ?",
            (title, cost_usd, usage_json, record_id),
        )


def delete_transcription(record_id: int) -> None:
    """Delete a single transcription record.

    Args:
        record_id: The transcription id to delete.
    """
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM transcriptions WHERE id = ?", (record_id,))


def _count_rows(conn: sqlite3.Connection) -> int:
    """Return how many transcriptions an open database holds."""
    return conn.execute("SELECT COUNT(*) FROM transcriptions").fetchone()[0]


def backup(path: Path | None = None, label: str = "") -> tuple[Path, int]:
    """Copy the history database beside itself, and check the copy.

    With SQLite's own backup, which is safe while the app runs: a plain file
    copy misses what is still in the ``-wal`` file. The copy is one file named
    ``transcriptions.db-backup-<date>-<time>``, which git ignores like the
    database; an existing file is never written over, and nothing deletes the
    copies. Only the database is copied, not ``data/runs`` or ``data/live``.

    Args:
        path: The database; the configured history when ``None``.
        label: What the copy was made for, put at the end of its name.

    Returns:
        The copy, and how many transcriptions it holds.

    Raises:
        BackupError: If there is no database, the copy cannot be made, or it
            does not pass SQLite's integrity check with every row in it; a
            copy that failed is removed.
    """
    path = path or _db_path()
    if not path.is_file():
        raise BackupError(f"There is no history to copy: {path} does not exist.")
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    name = f"{path.name}-backup-{stamp}" + (f"-{label}" if label else "")
    target = path.with_name(name)
    try:
        target.touch(exist_ok=False)
    except FileExistsError as exc:
        raise BackupError(f"{target} exists and was not written over.") from exc
    except OSError as exc:
        raise BackupError(f"The copy could not be made: {exc}") from exc
    try:
        with (
            closing(sqlite3.connect(path)) as source,
            closing(sqlite3.connect(target)) as copy,
        ):
            # One reading of the source for the count and the copy, so a row
            # saved meanwhile does not look like one that is missing.
            source.execute("BEGIN")
            rows = _count_rows(source)
            source.backup(copy)
            source.rollback()
            integrity = copy.execute("PRAGMA integrity_check").fetchone()[0]
            copied = _count_rows(copy)
    except sqlite3.Error as exc:
        target.unlink(missing_ok=True)
        raise BackupError(f"The copy could not be made: {exc}") from exc
    if integrity != "ok" or copied != rows:
        target.unlink(missing_ok=True)
        raise BackupError(
            f"The copy is not whole and was removed ({copied} of {rows} "
            f"entries; integrity check: {integrity})."
        )
    return target, rows
