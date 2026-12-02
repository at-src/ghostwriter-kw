"""Push-to-talk timing as a pure state machine, so it can be tested without a keyboard."""
from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Callable


class Mode(Enum):
    SILENT = "silent"
    VOICE = "voice"


class PushToTalk:
    def __init__(self, on_start: Callable[[Mode], bool], on_stop: Callable[[Mode], None],
                 on_cancel: Callable[[Mode, str], None], min_hold: float = 0.5,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.on_start, self.on_stop, self.on_cancel = on_start, on_stop, on_cancel
        self.min_hold, self.clock = min_hold, clock
        self._active: Mode | None = None
        self._down: Mode | None = None      # key held, also after a failed or finished start
        self._started_at = 0.0
        self._lock = threading.RLock()

    @property
    def active(self) -> Mode | None:
        return self._active

    def key_down(self, mode: Mode) -> None:
        with self._lock:
            if self._down is not None:      # auto-repeat, or the other mode's key while one is held
                return
            self._down = mode
            if self._active is None and self.on_start(mode):
                self._active, self._started_at = mode, self.clock()

    def key_up(self, mode: Mode) -> None:
        with self._lock:
            if self._down is not mode:
                return
            self._down = None
            if self._active is not mode:
                return
            self._active = None
            if self.clock() - self._started_at < self.min_hold:
                self.on_cancel(mode, "too_short")
            else:
                self.on_stop(mode)

    def other_key(self, is_esc: bool) -> None:
        with self._lock:
            mode = self._active
            if mode is None:
                return
            self._active = None
            self.on_cancel(mode, "esc" if is_esc else "shortcut")

    def limit_reached(self) -> None:
        with self._lock:
            mode = self._active
            if mode is None:
                return
            self._active = None
            self.on_stop(mode)
