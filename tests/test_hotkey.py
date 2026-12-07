"""A shortcut as it is typed into Settings: what is read, and what is refused."""

import pytest

import config
import hotkey
from hotkey import (
    MODIFIER_ALT,
    MODIFIER_CONTROL,
    MODIFIER_SHIFT,
    MODIFIER_WIN,
    Hotkey,
)


@pytest.mark.parametrize(
    ("typed", "read"),
    [
        (
            "ctrl+shift+space",
            Hotkey(MODIFIER_CONTROL | MODIFIER_SHIFT, 0x20, "Ctrl+Shift+Space"),
        ),
        # Any case, spaces, and the modifiers in any order.
        (" Shift + CTRL + Space ", Hotkey(0x0006, 0x20, "Ctrl+Shift+Space")),
        ("control+l", Hotkey(MODIFIER_CONTROL, ord("L"), "Ctrl+L")),
        ("alt+f9", Hotkey(MODIFIER_ALT, 0x78, "Alt+F9")),
        ("win+alt+7", Hotkey(MODIFIER_WIN | MODIFIER_ALT, ord("7"), "Alt+Win+7")),
        ("ctrl+\\", Hotkey(MODIFIER_CONTROL, 0xDC, "Ctrl+\\")),
        ("ctrl+backslash", Hotkey(MODIFIER_CONTROL, 0xDC, "Ctrl+\\")),
        # A function key may stand alone, or with Shift only.
        ("f24", Hotkey(0, 0x87, "F24")),
        ("shift+f1", Hotkey(MODIFIER_SHIFT, 0x70, "Shift+F1")),
    ],
)
def test_a_shortcut_is_read_as_it_is_typed(typed, read):
    assert hotkey.parse(typed) == read
    # What is shown and stored reads as the same shortcut.
    assert hotkey.parse(read.text) == read


@pytest.mark.parametrize(
    "typed",
    [
        "",
        None,
        "   ",
        "banana",
        "ctrl",  # no key
        "ctrl+shift",
        "ctrl+a+b",  # two keys
        "ctrl++a",
        "ctrl+",
        "f25",
        "f0",
        "ctrl+č",  # only the keys every keyboard has in the same place
        "ctrl+enter",
        # A letter, a digit or the space bar without Ctrl, Alt or Win would be
        # taken away from every program while typing.
        "a",
        "shift+a",
        "space",
        "shift+7",
        "f",
    ],
)
def test_what_is_no_shortcut_is_refused(typed):
    assert hotkey.parse(typed) is None


def test_the_apps_own_shortcut_is_one():
    own = hotkey.parse(config.LIVE_WINDOW_HOTKEY)

    assert own is not None
    # Not Ctrl+Alt with a key: on a keyboard with AltGr that types letters.
    both = MODIFIER_CONTROL | MODIFIER_ALT
    assert own.modifiers & both != both
