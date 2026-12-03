from types import SimpleNamespace

import numpy as np
import pytest

from ghostwriter.app.hotkey_win import HotkeyRouter
from ghostwriter.app.mic import is_silent
from ghostwriter.app.paste_win import InsertOutcome, insert_text
from ghostwriter.app.ptt import Mode, PushToTalk


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make_ptt(start_ok=True):
    events, clock = [], Clock()
    ptt = PushToTalk(lambda m: events.append(("start", m)) or start_ok,
                     lambda m: events.append(("stop", m)),
                     lambda m, r: events.append(("cancel", m, r)), min_hold=0.5, clock=clock)
    return ptt, events, clock


def key(name):
    return SimpleNamespace(name=name)


def test_router_maps_keys_and_ignores_modifiers():
    """Validates Requirements 1.1-1.6 and 1.8."""
    ptt, events, clock = make_ptt()
    taps = []
    r = HotkeyRouter(ptt, "right_ctrl", "right_alt", tap_mask=lambda: taps.append(1))
    r.press(key("ctrl_r"))
    r.press(key("ctrl_r"))           # auto-repeat
    r.press(key("alt_gr"))           # other mode while recording: ignored
    r.press(key("shift"))            # modifier: ignored
    clock.t = 1.0
    r.release(key("ctrl_r"))
    assert events == [("start", Mode.SILENT), ("stop", Mode.SILENT)]
    r.press(key("alt_r"))
    assert taps == [1] and ptt.active is Mode.VOICE
    r.press(SimpleNamespace(char="a"))   # a character key while held: a shortcut
    assert events[-1] == ("cancel", Mode.VOICE, "shortcut")
    r.release(key("alt_r"))
    r.press(key("ctrl_r"))
    r.press(key("esc"))
    assert events[-1] == ("cancel", Mode.SILENT, "esc")
    idle = []
    r.on_idle_esc = lambda: idle.append(1)
    r.press(key("esc"))                 # nothing recording: Esc turns the camera off
    assert idle == [1]


def test_short_hold_and_failed_start():
    """Validates Requirements 1.7 and 9.5."""
    ptt, events, clock = make_ptt()
    ptt.key_down(Mode.VOICE)
    clock.t = 0.2
    ptt.key_up(Mode.VOICE)
    assert events[-1] == ("cancel", Mode.VOICE, "too_short")
    ptt2, events2, _ = make_ptt(start_ok=False)
    ptt2.key_down(Mode.SILENT)
    ptt2.key_up(Mode.SILENT)
    assert events2 == [("start", Mode.SILENT)] and ptt2.active is None


class FakeClipboard:
    def __init__(self, text):
        self.text, self.seq = text, 1

    def get_text(self):
        return self.text

    def set_text(self, text):
        self.text, self.seq = text, self.seq + 1

    def sequence(self):
        return self.seq


def test_insert_pastes_and_restores():
    """Validates Requirements 6.1 and 6.2."""
    cb, pasted, later = FakeClipboard("old"), [], []
    out = insert_text("new text", 7, cb, lambda: 7, lambda: pasted.append(cb.text), wait=later.append)
    assert out is InsertOutcome.PASTED and pasted == ["new text"]
    later[0]()
    assert cb.text == "old"


def test_insert_copies_when_focus_moved_and_skips_empty():
    """Validates Requirements 6.4 and 6.5."""
    cb = FakeClipboard("old")
    assert insert_text("hi", 7, cb, lambda: 8, lambda: pytest.fail("must not paste")) is InsertOutcome.COPIED
    assert cb.text == "hi"
    assert insert_text("", 7, cb, lambda: 7, lambda: None) is InsertOutcome.EMPTY


def test_silence_detection():
    """Validates Requirement 4.4."""
    assert is_silent(np.zeros(16000, np.float32), 0.01)
    tone = (0.2 * np.sin(np.linspace(0, 400, 16000))).astype(np.float32)
    assert not is_silent(tone, 0.01)
