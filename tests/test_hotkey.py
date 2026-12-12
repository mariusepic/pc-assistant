from evdev import ecodes as E

from pc_assistant.hotkey import PTT

C, S = E.KEY_LEFTCTRL, E.KEY_LEFTSHIFT


def run(events):
    p, out = PTT(C, S), []
    for t, code, val in events:
        if code is None:
            out.append(p.tick(t))
        else:
            out.append(p.key(code, val, t))
    return [x for x in out if x]


def test_hold_and_release():
    assert run([(0, C, 1), (0.05, S, 1), (0.3, None, 0), (1.0, S, 0)]) == ["start", "stop"]


def test_quick_tap_does_nothing():
    assert run([(0, C, 1), (0.05, S, 1), (0.1, S, 0), (0.12, C, 0), (0.5, None, 0)]) == []


def test_shortcut_never_starts():
    assert run([(0, C, 1), (0.02, S, 1), (0.05, E.KEY_T, 1), (0.5, None, 0)]) == []


def test_key_mid_hold_cancels():
    assert run([(0, C, 1), (0, S, 1), (0.3, None, 0), (0.5, E.KEY_T, 1)]) == ["start", "cancel"]


def test_autorepeat_ignored():
    assert run([(0, C, 1), (0, S, 1), (0.1, C, 2), (0.3, None, 0), (0.4, C, 2)]) == ["start"]


def test_ctrl_a_typing():
    assert run([(0, C, 1), (0.05, E.KEY_A, 1), (0.1, S, 1), (0.5, None, 0)]) == []
