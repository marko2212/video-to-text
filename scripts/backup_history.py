"""Copy the history database beside itself and check the copy (``make backup``).

    uv run --no-sync python scripts/backup_history.py

Safe while the app runs. Prints the copy's path, its entries and its size, never
what is in them. The work is done by :func:`db.backup`.
"""

import sys
from pathlib import Path

# Run from the repo root or from scripts/: the app modules live one level up.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import db
from exceptions import BackupError
from logger import get_logger

logger = get_logger("backup")


def main() -> None:
    """Back up the configured history, or say why it could not be done."""
    try:
        copy, rows = db.backup()
    except BackupError as exc:
        raise SystemExit(str(exc)) from exc
    size_mb = copy.stat().st_size / (1024 * 1024)
    logger.info("Backup: %s (%d entries, %.1f MB, checked)", copy, rows, size_mb)


if __name__ == "__main__":
    main()
