"""Tests for the SQLite history layer."""

import db


def test_add_and_get_roundtrip():
    db.init_db()
    record_id = db.add_transcription(
        filename="call.mp3",
        source_type="audio",
        model="whisper-1",
        with_timestamps=True,
        transcript="hello world",
        srt="1\n00:00:00,000 --> 00:00:01,000\nhello",
        file_size_mb=1.23,
    )

    record = db.get_transcription(record_id)
    assert record is not None
    assert record["transcript"] == "hello world"
    assert record["srt"].startswith("1")
    assert record["with_timestamps"] == 1  # bool stored as int
    assert record["file_size_mb"] == 1.23
    assert record["created_at"]  # auto timestamp


def test_list_is_newest_first_and_lightweight():
    db.init_db()
    first = db.add_transcription("a.mp3", "audio", "whisper-1", False, "first")
    second = db.add_transcription(
        "b.mkv", "video", "gpt-4o-transcribe", False, "second"
    )

    rows = db.list_transcriptions()
    # `in` on a sqlite3.Row checks values, so compare against the key list.
    columns = rows[0].keys()
    assert [r["id"] for r in rows] == [second, first]  # DESC order
    assert "transcript" not in columns  # large columns omitted


def test_the_list_can_be_searched_and_turned_oldest_first():
    """The owner, 2026-12-07: "a search here on History, and sorting by date
    ascending and descending"."""
    db.init_db()
    plan = db.add_transcription(
        "Plan nedelje.mkv", "video", "whisper-1", False, "Cena je dogovorena."
    )
    call = db.add_transcription(
        "poziv.amr", "audio", "gpt-4o-transcribe", False, "Čekamo ČETVRTAK", title="Rok"
    )
    cyrillic = db.add_transcription(
        "live.txt", "audio", "gpt-live-transcribe", False, "Ово је ТЕСТ, један два"
    )

    def found(search, **how):
        return [row["id"] for row in db.list_transcriptions(search, **how)]

    assert found("") == [cyrillic, call, plan]
    assert found("", oldest_first=True) == [plan, call, cyrillic]
    # In the name, the title, the model and the transcript; any case, also of
    # letters SQLite does not fold itself.
    assert found("PLAN") == [plan]
    assert found("rok") == [call]
    assert found("gpt-4o") == [call]
    assert found("četvrtak") == [call]
    assert found("тест") == [cyrillic]
    # Every word must be there, in any order; a row with only one is not.
    assert found("dogovorena cena") == [plan]
    assert found("cena četvrtak") == []
    # What is typed is looked for as it stands, not read as a pattern.
    assert found("%") == []
    assert found("' OR 1=1 --") == []
    assert db.count_transcriptions() == 3
    columns = db.list_transcriptions("cena")[0].keys()
    assert "transcript" not in columns


def test_delete_removes_record():
    db.init_db()
    record_id = db.add_transcription("x.wav", "audio", "whisper-1", False, "text")

    db.delete_transcription(record_id)

    assert db.get_transcription(record_id) is None
    assert db.list_transcriptions() == []


def test_elapsed_seconds_roundtrips():
    db.init_db()
    record_id = db.add_transcription(
        filename="meeting.mkv",
        source_type="video",
        model="whisper-1",
        with_timestamps=False,
        transcript="text",
        elapsed_seconds=154.5,
    )

    assert db.get_transcription(record_id)["elapsed_seconds"] == 154.5
    # The history list renders it, so it must survive the lightweight query too.
    assert db.list_transcriptions()[0]["elapsed_seconds"] == 154.5


def test_init_db_migrates_a_database_without_the_newer_columns():
    # Recreate the original schema: no `provider`, no `elapsed_seconds`.
    conn = db._connect()
    try:
        conn.execute(
            """
            CREATE TABLE transcriptions (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                filename         TEXT NOT NULL,
                source_type      TEXT NOT NULL,
                model            TEXT NOT NULL,
                with_timestamps  INTEGER NOT NULL,
                transcript       TEXT NOT NULL,
                srt              TEXT,
                audio_path       TEXT,
                file_size_mb     REAL,
                duration_minutes REAL,
                created_at       TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            )
            """
        )
        conn.execute(
            "INSERT INTO transcriptions "
            "(filename, source_type, model, with_timestamps, transcript) "
            "VALUES ('old.mp3', 'audio', 'whisper-1', 0, 'existing history')"
        )
        conn.commit()
    finally:
        conn.close()

    db.init_db()

    rows = db.list_transcriptions()
    assert len(rows) == 1, "pre-existing history must survive the migration"
    assert rows[0]["elapsed_seconds"] is None
    assert rows[0]["cost_usd"] is None
    assert rows[0]["title"] is None
    assert db.get_transcription(rows[0]["id"])["transcript"] == "existing history"
    # And the migrated database still accepts new rows with the new columns.
    new_id = db.add_transcription(
        "new.mp3", "audio", "whisper-1", False, "fresh", elapsed_seconds=12.0
    )
    assert db.get_transcription(new_id)["elapsed_seconds"] == 12.0


def test_pragmas_are_applied():
    conn = db._connect()
    try:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    finally:
        conn.close()
    assert journal_mode.lower() == "wal"
    assert foreign_keys == 1


def test_cost_and_usage_roundtrip():
    db.init_db()
    record_id = db.add_transcription(
        "call.amr",
        "audio",
        "gpt-4o-transcribe",
        False,
        "text",
        cost_usd=0.0123,
        usage_json='{"cost_usd": 0.0123}',
    )
    assert db.get_transcription(record_id)["usage_json"] == '{"cost_usd": 0.0123}'
    assert db.list_transcriptions()[0]["cost_usd"] == 0.0123


def test_preferences_roundtrip_and_overwrite():
    db.init_db()
    assert db.get_preferences() == {}

    db.set_preference("title_mode", "append")
    db.set_preference("title_mode", "replace")
    db.set_preference("title_model", "gpt-5.4-mini")

    assert db.get_preferences() == {
        "title_mode": "replace",
        "title_model": "gpt-5.4-mini",
    }


def test_a_switch_is_what_settings_chose_else_what_it_is_given():
    # Before any page or command made the tables: what `.env` says holds.
    assert db.preference_on("serbian_latin", True)
    assert not db.preference_on("serbian_latin", False)

    db.init_db()
    assert db.preference_on("serbian_latin", True)

    db.set_preference("serbian_latin", "off")
    assert not db.preference_on("serbian_latin", True)
    db.set_preference("serbian_latin", "on")
    assert db.preference_on("serbian_latin", False)

    # A value that is neither is no choice.
    db.set_preference("serbian_latin", "perhaps")
    assert db.preference_on("serbian_latin", True)
    assert not db.preference_on("serbian_latin", False)


def test_a_new_title_replaces_the_old_one_with_its_cost():
    db.init_db()
    record_id = db.add_transcription(
        "call.wav", "audio", "whisper-1", False, "t", cost_usd=0.06, title="Old"
    )

    db.set_title(record_id, "New", 0.061, '{"cost_usd": 0.061}')

    saved = db.get_transcription(record_id)
    assert saved["title"] == "New"
    assert saved["cost_usd"] == 0.061
    assert saved["usage_json"] == '{"cost_usd": 0.061}'
    assert saved["transcript"] == "t"


def test_a_title_is_stored_beside_the_file_name():
    db.init_db()
    record_id = db.add_transcription(
        "Meeting Recording.mp4", "video", "whisper-1", False, "t", title="Budget"
    )

    assert db.get_transcription(record_id)["filename"] == "Meeting Recording.mp4"
    # History labels are built from the lightweight list.
    assert db.list_transcriptions()[0]["title"] == "Budget"
