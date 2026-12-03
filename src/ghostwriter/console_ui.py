"""Small console prompts for the setup screen: an arrow-key menu and "press the key you want"."""
from __future__ import annotations

import os
import sys
import threading

CYAN, DIM, BOLD, RESET = "\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[0m"


def interactive_console() -> bool:
    return sys.platform == "win32" and sys.stdin.isatty() and sys.stdout.isatty()


def _enable_ansi() -> None:
    if sys.platform == "win32":
        os.system("")   # turns on ANSI escape handling in the Windows console


def arrow_select(title: str, options: list[tuple[str, str, str]], default: int = 0) -> str:
    """Up/Down to move, Enter to choose. options: (value, label, hint). Returns the chosen value."""
    import msvcrt

    _enable_ansi()
    i = default
    print(f"\n{BOLD}{title}{RESET}  {DIM}(Up/Down, Enter){RESET}")

    def draw(first: bool) -> None:
        if not first:
            sys.stdout.write(f"\x1b[{len(options)}F")
        for j, (_, label, hint) in enumerate(options):
            mark = f"{CYAN}> {label}{RESET}" if j == i else f"  {label}"
            tail = f"  {DIM}{hint}{RESET}" if hint else ""
            sys.stdout.write(f"\x1b[2K{mark}{tail}\n")
        sys.stdout.flush()

    draw(True)
    while True:
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            key = msvcrt.getwch()
            if key == "H":
                i = (i - 1) % len(options)
            elif key == "P":
                i = (i + 1) % len(options)
        elif ch in ("\r", "\n"):
            return options[i][0]
        elif ch.isdigit() and 1 <= int(ch) <= len(options):
            i = int(ch) - 1
        elif ch == "\x03":
            raise KeyboardInterrupt
        draw(False)


def capture_key(prompt: str, allowed: dict[str, str], timeout: float = 20.0) -> str | None:
    """Wait for the user to press one of the allowed keys. allowed: pynput key name -> setting name."""
    try:
        from pynput import keyboard
    except Exception:
        return None
    print(f"{prompt}  {DIM}(press it now){RESET}")
    found: dict[str, str] = {}
    done = threading.Event()

    def on_press(key):
        name = getattr(key, "name", None)
        if name in allowed:
            found["key"] = allowed[name]
            done.set()
            return False
        return None

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    done.wait(timeout)
    listener.stop()
    return found.get("key")
