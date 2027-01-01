# CLAUDE.md — rules for working in this repo

Living docs: [docs/PROJECT.md](docs/PROJECT.md) (goal, architecture, **decisions with
reasons**, done / next, journal) · public docs: [README.md](README.md) ·
screenshots: [docs/screenshots/](docs/screenshots/).

**Read `docs/PROJECT.md` §3 before changing behaviour** — most "why is it like this?"
questions are already answered there (and several choices are workarounds for real bugs).

## Documentation rule

After any significant work, update **docs/PROJECT.md** in the same pass
(Done / Next / Decisions / Journal — entry `### YYYY-MM-DD — title`, newest on top).
User-facing changes (formats, flags, `.env` keys, commands) must also land in README.
A change to the command line (commands, options, statuses, notices) also lands in
`.claude/skills/video-to-text/SKILL.md`, in the same commit: it is what Claude reads to drive it.

## Invariants

- **Never commit unprompted** — the owner says when to commit.
- **Never add a `Co-authored-by` trailer** (it was scrubbed from the whole history).
- **Never print or echo the API key**, not even in tests — an env var emptied or deleted
  to hide it comes back with the real value from `.env`. Only a variable with a value wins
  over the file (since 2027-01-02, `tests/test_config.py`): set a made-up key, not an empty one.
- **Constants live in `config.py` only** — no format lists, model names, or limits
  duplicated in `app.py` / `transcribe.py`.
- **`app.py` is UI only** — no ffmpeg, IO, or API calls inline; that belongs in
  `audio.py` / `transcribe.py` / `live.py` (which must stay Streamlit-free). A live
  session is its own process (`cli.py live`), never a thread of the page.
- **The order of a run lives in `runs.py`** (the page and `cli.py` share it). It sets results
  one by one: Stop points for the page, none between the History row and the discard (§3).
- **Never widen `.gitignore` to `*.db`** — only `data/transcriptions.db` (+ `-*`).
- Local backend stays **`device="cpu"`** by default; CUDA is opt-in via `LOCAL_DEVICE`.
- **The real `data/`, `uploads/` and `temp/` hold confidential client meetings.** Anything
  that runs app code outside normal use — scripts, AppTest, subagents, a second instance —
  sets `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR` to a scratch folder (a July agent wrote test rows
  into the real history). Real data is read only read-only, as aggregates; history rows
  are changed only with the owner's OK and after a checked copy (`make backup`, or
  `db.backup(label="before-…")`).

## Code conventions

- **Functional-first.** Classes only where natural (Pydantic Settings, service clients).
- **Modern type hints** (PEP 585/604) everywhere; target Python **3.12+**.
- **Google-style docstrings** on modules and public functions.
- **No `print()`** — `logger.get_logger(__name__)`. **No bare `Exception`** — use
  `exceptions.py`. **No scattered `os.getenv`** — `config.get_settings()`.
- Prefer `pathlib`. Must pass `ruff check` + `ruff format`.

## Dev commands

`make run` · `make lint` / `make format` · `make test` · `make check` (CI gate) · `make backup` (a checked copy of the history) · command line: `scripts/v2t.bat` (README → Command line; in real use it writes the real History) · README screenshots + demo GIF: `scripts/dev/readme-screenshots/run.ps1` (demo data, isolated copy).

**The live window is tried with the owner's kept choices, not with an empty database:**
`uv run --no-sync python scripts/dev/live-window/try_window.py --out <folder> --kept-size <w,h> --open`
(a made-up session, pictures and widths; `--code <copy>` for the code as it was;
`--stay` for the window that stands with the app, with Start in it). Read
`live_window_size` and `live_window_open` from the real preferences first, read-only. The
width fault was reported twice (2026-12-15, 2026-12-28): the first fix was tried with nothing kept.

**Syncing:** `make sync` / `upgrade` / `reset` keep the offline backend when it is installed
(`EXTRAS` in the Makefile); `make sync-local` adds it. The same holds for the live
transcript's sound capture (the `live` extra, `make sync-live`). **Plain `uv sync` uninstalls both**
(uv sync is exact) — use `uv sync --extra local`, or `uv run --no-sync` to avoid syncing.

Tests run without network or ffmpeg. CI runs `make check` on push/PR **with no ffmpeg** (this
machine has it), so before a push also run, in Git Bash (a missing ffprobe broke CI 2026-10-03):
`PATH="$(echo "$PATH" | tr ':' '\n' | grep -vi ffmpeg | paste -sd:)" .venv/Scripts/python.exe -m pytest -q`

## Commit messages

**Conventional Commits**: `<type>(<scope>): <short summary>` — imperative, lowercase,
no trailing period. Types: `feat`, `fix`, `docs`, `refactor`, `chore`, `test`, `perf`,
`style`, `build`, `ci`. Example: `fix(transcribe): offset subtitle timestamps per segment`
