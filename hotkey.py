r"""A keyboard shortcut that works from any program: read as text, kept as codes.

The small window of a live transcript is hidden and shown again with one
(:mod:`live_window` registers it with Windows). Here is only how a shortcut is
written and read, with no window and no Windows call in it, so the page that
offers the setting and the tests can use it anywhere.

Written as its keys joined by ``+``, in any case and with spaces allowed:
``ctrl+shift+space``, ``Alt + F9``, ``ctrl+\``. The modifiers are ``ctrl``,
``alt``, ``shift`` and ``win``; the key is a letter, a digit, ``F1`` to
``F24``, ``space`` or ``\``.
"""

from dataclasses import dataclass

# Windows' modifier flags (``RegisterHotKey``), in the order they are written.
MODIFIER_CONTROL = 0x0002
MODIFIER_ALT = 0x0001
MODIFIER_SHIFT = 0x0004
MODIFIER_WIN = 0x0008
_MODIFIERS: dict[str, tuple[int, str]] = {
    "ctrl": (MODIFIER_CONTROL, "Ctrl"),
    "control": (MODIFIER_CONTROL, "Ctrl"),
    "alt": (MODIFIER_ALT, "Alt"),
    "shift": (MODIFIER_SHIFT, "Shift"),
    "win": (MODIFIER_WIN, "Win"),
    "windows": (MODIFIER_WIN, "Win"),
}
_MODIFIER_ORDER = (MODIFIER_CONTROL, MODIFIER_ALT, MODIFIER_SHIFT, MODIFIER_WIN)
# Windows' virtual-key codes of the keys that have a name here. The backslash
# is the key that types it on a US keyboard (on a Serbian one: ž).
_NAMED_KEYS: dict[str, tuple[int, str]] = {
    "space": (0x20, "Space"),
    "\\": (0xDC, "\\"),
    "backslash": (0xDC, "\\"),
}
_FIRST_FUNCTION_KEY = 0x70
_FUNCTION_KEYS = 24


@dataclass(frozen=True)
class Hotkey:
    """One shortcut.

    Attributes:
        modifiers: The ``MODIFIER_`` flags held with the key, added up.
        key: The key's virtual-key code.
        text: The shortcut as it is shown and stored: ``Ctrl+Shift+Space``.
    """

    modifiers: int
    key: int
    text: str


def _key(name: str) -> tuple[int, str] | None:
    """Return a key's code and its written form; ``None`` when it is no key here."""
    if name in _NAMED_KEYS:
        return _NAMED_KEYS[name]
    if len(name) == 1 and name.isascii() and name.isalnum():
        return ord(name.upper()), name.upper()
    if name[:1] == "f" and name[1:].isdigit() and 1 <= int(name[1:]) <= _FUNCTION_KEYS:
        number = int(name[1:])
        return _FIRST_FUNCTION_KEY + number - 1, f"F{number}"
    return None


def parse(text: str | None) -> Hotkey | None:
    """Read a shortcut as it was typed or stored.

    Args:
        text: For example ``"ctrl+shift+space"``; ``None`` for nothing.

    Returns:
        The shortcut; ``None`` when the text is not one the app takes: no
        key or more than one, a name it does not know, or a letter, a digit
        or the space bar without Ctrl, Alt or Win (that would take the key
        away from every program while typing). A function key may stand
        alone.
    """
    parts = [part.strip().lower() for part in (text or "").split("+")]
    modifiers = 0
    keys: list[tuple[int, str]] = []
    for part in parts:
        if part in _MODIFIERS:
            modifiers |= _MODIFIERS[part][0]
            continue
        key = _key(part)
        if key is None:
            return None
        keys.append(key)
    if len(keys) != 1:
        return None
    code, name = keys[0]
    held = modifiers & (MODIFIER_CONTROL | MODIFIER_ALT | MODIFIER_WIN)
    function = 0 <= code - _FIRST_FUNCTION_KEY < _FUNCTION_KEYS
    if not held and not function:
        return None
    names = dict(_MODIFIERS.values())
    written = [names[flag] for flag in _MODIFIER_ORDER if modifiers & flag]
    return Hotkey(modifiers, code, "+".join([*written, name]))
