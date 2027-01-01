"""A missing ffmpeg: what the code raises and what the page shows (no ffmpeg needed).

Also where an upload's working copy goes when its name is taken.
"""

import errno
import io
import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import audio
import config
from audio import missing_tools as real_missing_tools  # conftest patches the name
from exceptions import FfmpegMissingError

_APP = """
import app
app.main()
"""


def _not_installed(*args, **kwargs):
    # What subprocess raises on Windows when the program is not on PATH.
    raise FileNotFoundError(2, "The system cannot find the file specified")


class _Upload(io.BytesIO):
    """What Streamlit gives for an uploaded file, as far as the code looks."""

    def __init__(self, name: str, content: bytes):
        super().__init__(content)
        self.name = name


def _saved_names() -> list[str]:
    return sorted(path.name for path in config.get_settings().upload_dir.iterdir())


def test_a_taken_name_gets_a_number_and_nothing_is_written_over():
    first = audio.save_uploaded_file(_Upload("call.wav", b"first"))
    # As long as the first: told apart by what is in it.
    second = audio.save_uploaded_file(_Upload("call.wav", b"other"))
    third = audio.save_uploaded_file(_Upload("call.wav", b"third one"))

    assert [p.name for p in (first, second, third)] == [
        "call.wav",
        "call (2).wav",
        "call (3).wav",
    ]
    assert first.read_bytes() == b"first"
    assert second.read_bytes() == b"other"
    assert third.read_bytes() == b"third one"


def test_the_same_file_uploaded_again_uses_the_copy_it_has():
    audio.save_uploaded_file(_Upload("call.wav", b"first"))
    second = audio.save_uploaded_file(_Upload("call.wav", b"other"))
    long_ago = time.time() - 23 * 3600
    os.utime(second, (long_ago, long_ago))

    assert audio.save_uploaded_file(_Upload("call.wav", b"other")) == second

    assert _saved_names() == ["call (2).wav", "call.wav"]
    # It counts as new: a day-old copy is cleared when a page is opened.
    assert time.time() - second.stat().st_mtime < 60


def test_a_large_copy_is_compared_to_its_end():
    megabyte = b"x" * (1024 * 1024)
    audio.save_uploaded_file(_Upload("long.wav", megabyte + b"a"))
    audio.save_uploaded_file(_Upload("long.wav", megabyte + b"b"))
    audio.save_uploaded_file(_Upload("long.wav", megabyte + b"a"))
    assert _saved_names() == ["long (2).wav", "long.wav"]


def test_a_copy_cut_short_does_not_keep_the_name(monkeypatch):
    """A full disk: the next try must not become ``call (2).wav``."""

    class _FullDisk(io.FileIO):
        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

    uploads = config.get_settings().upload_dir
    with monkeypatch.context() as patched:
        patched.setattr(audio.Path, "open", lambda self, mode: _FullDisk(self, mode))
        with pytest.raises(OSError, match="No space left"):
            audio.save_uploaded_file(_Upload("call.wav", b"first"))
    assert list(uploads.iterdir()) == []

    assert audio.save_uploaded_file(_Upload("call.wav", b"first")).name == "call.wav"


def test_missing_tools_names_only_the_programs_not_on_path(monkeypatch):
    found = {"ffmpeg": "C:/ffmpeg/bin/ffmpeg.exe"}
    monkeypatch.setattr(audio.shutil, "which", found.get)

    assert real_missing_tools() == ["ffprobe"]


def test_missing_tools_is_empty_when_both_are_found(monkeypatch):
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"C:/bin/{name}.exe")

    assert real_missing_tools() == []


def test_the_message_names_the_programs_the_command_and_the_restart():
    message = audio.missing_tools_message(["ffmpeg", "ffprobe"])

    assert message.startswith("**ffmpeg** and **ffprobe** were not found")
    assert f"`{config.FFMPEG_WINDOWS_INSTALL}`" in message
    assert "close the app and start it again" in message


def test_to_wav_without_ffmpeg_says_ffmpeg_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.ffmpeg, "run", _not_installed)

    with pytest.raises(FfmpegMissingError, match=r"^\*\*ffmpeg\*\* was not found"):
        audio.to_wav(tmp_path / "talk.mp4", tmp_path / "talk.wav")


def test_to_preview_without_ffmpeg_says_ffmpeg_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.ffmpeg, "run", _not_installed)

    with pytest.raises(FfmpegMissingError, match=r"^\*\*ffmpeg\*\* was not found"):
        audio.to_preview(tmp_path / "talk.amr", tmp_path / "talk.mp3")


def test_the_page_says_at_the_top_that_ffmpeg_is_missing(monkeypatch):
    monkeypatch.setattr(audio, "missing_tools", lambda: ["ffmpeg", "ffprobe"])

    test = AppTest.from_string(_APP, default_timeout=30).run()

    [error] = test.error
    assert error.value.startswith("**ffmpeg** and **ffprobe** were not found")


def test_the_page_shows_no_warning_when_both_are_installed():
    test = AppTest.from_string(_APP, default_timeout=30).run()

    assert not test.error
