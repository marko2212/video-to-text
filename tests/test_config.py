"""Where settings come from: the environment, then the app folder's ``.env``.

Every key here is made up; the developer's own ``.env`` is never read.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

import config

_REPORT = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
import config
settings = config.get_settings()
print(json.dumps({
    "key": settings.openai_api_key,
    "frames": settings.frame_max_count,
    "data": str(settings.data_dir),
    "environment": os.environ.get("OPENAI_API_KEY"),
}))
"""


def _env_file(folder, *lines):
    path = folder / ".env"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def report(tmp_path):
    """Read the settings as the app does, in a process of its own.

    On a copy of ``config.py`` in ``above/app``, started from ``elsewhere``: in
    the tests' own process no file is read, and the real one must not be.
    """
    app, elsewhere = tmp_path / "above" / "app", tmp_path / "elsewhere"
    app.mkdir(parents=True)
    elsewhere.mkdir()
    shutil.copy(config.BASE_DIR / "config.py", app)
    script = tmp_path / "report.py"
    script.write_text(_REPORT, encoding="utf-8")
    clean = {
        name: value
        for name, value in os.environ.items()
        if name.lower() not in config.Settings.model_fields
    }

    def run(**variables):
        done = subprocess.run(
            [sys.executable, str(script), str(app)],
            cwd=elsewhere,
            env={**clean, **variables},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def test_only_the_app_folder_s_file_is_read(tmp_path, report):
    """Another project's ``.env``, or one further up, is not this app's."""
    _env_file(tmp_path / "above" / "app", "OPENAI_API_KEY=made-up-of-the-app")
    _env_file(tmp_path / "above", "FRAME_MAX_COUNT=11")
    _env_file(tmp_path / "elsewhere", "OPENAI_API_KEY=of-another", "FRAME_MAX_COUNT=7")

    assert report() == {
        "key": "made-up-of-the-app",
        "frames": config.DEFAULT_FRAME_MAX_COUNT,
        "data": str(tmp_path / "above" / "app" / "data"),
        # Read by the settings, not copied into the environment, where every
        # child process (ffmpeg, the file window) would get the key too.
        "environment": None,
    }


def test_the_environment_wins_over_the_file(tmp_path, report):
    """The file used to win: a scratch ``DATA_DIR`` gave way to the real one."""
    real, scratch = tmp_path / "real", tmp_path / "scratch"
    _env_file(
        tmp_path / "above" / "app", "OPENAI_API_KEY=made-up-in-file", f"DATA_DIR={real}"
    )

    seen = report(OPENAI_API_KEY="made-up-in-environment", DATA_DIR=str(scratch))

    assert seen["key"] == "made-up-in-environment"
    assert seen["data"] == str(scratch)
    assert scratch.exists()
    assert not real.exists()


def test_the_example_file_copied_as_it_is_gives_no_key(tmp_path, report):
    """Its placeholder passed for a key: the page said "Loaded from `.env`" and
    offered no field, and OpenAI refused the first run."""
    shutil.copy(config.BASE_DIR / ".env.example", tmp_path / "above" / "app" / ".env")
    seen = report()
    assert seen["key"] is None
    assert seen["frames"] == config.DEFAULT_FRAME_MAX_COUNT


@pytest.mark.parametrize("cleared", [{"OPENAI_API_KEY": ""}, {}])
def test_a_cleared_variable_comes_back_from_the_file(tmp_path, report, cleared):
    """Emptied or deleted, it does not hide the real key (CLAUDE.md, Invariants)."""
    _env_file(tmp_path / "above" / "app", "OPENAI_API_KEY=made-up-in-file")
    assert report(**cleared)["key"] == "made-up-in-file"


def test_an_empty_line_of_the_file_sets_nothing(tmp_path, report):
    """It used to blank a key that was set in the environment."""
    _env_file(tmp_path / "above" / "app", "OPENAI_API_KEY=", "FRAME_MAX_COUNT=")
    seen = report(OPENAI_API_KEY="made-up-in-environment")
    assert seen["key"] == "made-up-in-environment"
    assert seen["frames"] == config.DEFAULT_FRAME_MAX_COUNT
    assert report()["key"] is None
