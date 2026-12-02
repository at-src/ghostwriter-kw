---
inclusion: fileMatch
fileMatchPattern: ["src/ghostwriter/app/**", "tests/**/test_input_output.py", "tests/**/test_controller.py"]
---

# Desktop integration on Windows

## Focus

- The overlay never takes focus: it keeps the `WS_EX_NOACTIVATE` and `WS_EX_TOOLWINDOW` styles, and nothing calls `focus_force` or activates it.
- Text goes only to the window that had focus when the hotkey was pressed. If focus has moved, the text goes to the clipboard and the overlay says so.

## Keyboard

- The hook acts only on the configured hotkeys and Esc. For any other key it notes that a non-modifier key was pressed, never which one. Nothing stores or logs keys.
- Keystrokes that Ghostwriter injects itself (the Ctrl+V paste, the Alt mask key) are filtered out with the `LLKHF_INJECTED` flag.
- Paste uses the V virtual-key code, so it works on every keyboard layout.

## Clipboard

- Save the previous text, paste, then restore it after a short delay only if the clipboard sequence number is unchanged.
- `OpenClipboard` is retried briefly; a busy clipboard is reported, never waited on forever.

## Threads

- Tk runs on the main thread. Other threads only post to the overlay's queue.
- Recognition runs on a worker thread, never on the hotkey thread.
- The tray runs on its own thread through `pystray`'s detached mode.

## Devices

- The camera is opened on the first silent dictation and released after `camera_idle_seconds` without use. Frames are kept only while recording or while the framing check is open.
- The microphone stream is open only for the length of a voice dictation.
