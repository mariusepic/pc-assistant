import pytest
from evdev import ecodes as E

from pc_assistant.desktop.input import _US, parse_combo


def test_combo():
    assert parse_combo("ctrl+shift+t") == [E.KEY_LEFTCTRL, E.KEY_LEFTSHIFT, E.KEY_T]
    assert parse_combo("Alt+F4") == [E.KEY_LEFTALT, E.KEY_F4]
    assert parse_combo("super") == [E.KEY_LEFTMETA]
    assert parse_combo("ctrl + l") == [E.KEY_LEFTCTRL, E.KEY_L]
    assert parse_combo("enter") == [E.KEY_ENTER]
    assert parse_combo("ctrl+/") == [E.KEY_LEFTCTRL, E.KEY_SLASH]


def test_bad_combo():
    with pytest.raises(ValueError):
        parse_combo("ctrl+nosuchkey")
    with pytest.raises(ValueError):
        parse_combo("")


def test_us_layout():
    assert _US["A"] == (E.KEY_A, True)
    assert _US["a"] == (E.KEY_A, False)
    assert _US["@"] == (E.KEY_2, True)
    assert _US[":"] == (E.KEY_SEMICOLON, True)
    assert all(chr(c) in _US for c in range(32, 127))
