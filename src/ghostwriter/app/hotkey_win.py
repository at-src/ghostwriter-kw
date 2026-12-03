"""Global hotkeys on Windows through a pynput keyboard hook.

Only the two configured keys and Esc are acted on. For any other key the listener notes
only that a non-modifier key was pressed; it never stores which key.
"""
from __future__ import annotations

from .ptt import Mode, PushToTalk

LLKHF_INJECTED = 0x10   # set on keystrokes sent by programs, such as Ghostwriter's own Ctrl+V
MASK_VK = 0xE8          # an unassigned key, tapped so that releasing Alt does not open app menus

KEY_NAMES = {
    "right_ctrl": ("ctrl_r",),
    "right_alt": ("alt_r", "alt_gr"),   # AltGr on many European layouts
    "left_alt": ("alt_l",),
    "right_shift": ("shift_r",),
}
MODIFIER_NAMES = {"ctrl", "ctrl_l", "ctrl_r", "alt", "alt_l", "alt_r", "alt_gr", "shift", "shift_l",
                  "shift_r", "cmd", "cmd_l", "cmd_r"}


def key_name(key) -> str | None:
    """pynput Key -> its name ('ctrl_r', 'esc' …); None for character keys."""
    name = getattr(key, "name", None)
    return name if isinstance(name, str) else None


class HotkeyRouter:
    """Maps key events to the push-to-talk state machine. Independent of pynput for testing."""

    def __init__(self, ptt: PushToTalk, silent_key: str, voice_key: str, tap_mask=None, on_idle_esc=None) -> None:
        self.ptt = ptt
        self.on_idle_esc = on_idle_esc    # Esc with no recording running: turn the camera off
        self.keys = {name: Mode.SILENT for name in KEY_NAMES[silent_key]}
        self.keys.update({name: Mode.VOICE for name in KEY_NAMES[voice_key]})
        self.tap_mask = tap_mask

    def press(self, key) -> None:
        name = key_name(key)
        if name in self.keys:
            if name.startswith("alt") and self.tap_mask and self.ptt.active is None:
                self.tap_mask()
            self.ptt.key_down(self.keys[name])
        elif name == "esc":
            if self.ptt.active is None:
                if self.on_idle_esc:
                    self.on_idle_esc()
            else:
                self.ptt.other_key(is_esc=True)
        elif name not in MODIFIER_NAMES:
            self.ptt.other_key(is_esc=False)

    def release(self, key) -> None:
        name = key_name(key)
        if name in self.keys:
            self.ptt.key_up(self.keys[name])


class HotkeyListener:
    def __init__(self, router: HotkeyRouter, setup_combo: str = "", on_setup=None) -> None:
        self.router = router
        self._listener = None
        self.setup_combo, self.on_setup = setup_combo, on_setup
        self._setup_listener = None

    @staticmethod
    def _tap_mask() -> None:
        from pynput import keyboard
        try:
            kc = keyboard.KeyCode.from_vk(MASK_VK)
            c = keyboard.Controller()
            c.press(kc)
            c.release(kc)
        except Exception:
            pass

    def start(self) -> None:
        from pynput import keyboard

        self.router.tap_mask = self._tap_mask

        def event_filter(msg, data):
            return not (data.flags & LLKHF_INJECTED)

        self._listener = keyboard.Listener(on_press=self.router.press, on_release=self.router.release,
                                           win32_event_filter=event_filter)
        self._listener.daemon = True
        self._listener.start()
        if self.setup_combo and self.on_setup:
            try:
                self._setup_listener = keyboard.GlobalHotKeys({self.setup_combo: self.on_setup})
                self._setup_listener.daemon = True
                self._setup_listener.start()
            except ValueError:
                pass   # an invalid key combination leaves only the tray item

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
        if self._setup_listener is not None:
            self._setup_listener.stop()
