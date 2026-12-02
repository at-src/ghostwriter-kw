---
name: run-and-debug
description: How to run Ghostwriter's setup, framing check, app, engine and file transcription, and what to do for each overlay message or engine error. Use when Ghostwriter does not start, types nothing, or recognises badly.
---

# Running and debugging Ghostwriter

All commands run through the project environment: `.venv/Scripts/ghostwriter …` on Windows.

## 1. Check the parts one at a time

1. `ghostwriter setup` — reports the GPU and which silent model fits; downloads and checks the models.
2. `ghostwriter check` — camera preview. Every line should read OK: face found, size, light, facing the camera.
3. `ghostwriter engine` — runs the engine in the foreground, so its errors are visible. In another terminal, `curl http://127.0.0.1:8765/health` should show `"state": "ready"`.
4. `ghostwriter transcribe <file> --mode voice --raw`, then `--mode silent` on a short clip of a face — tests recognition without hotkeys or the desktop.
5. `ghostwriter app` — the full app.

## 2. Overlay messages

| Message | Meaning | Fix |
|---|---|---|
| Engine not ready | The engine is loading or failed to load | Wait for "Ready"; otherwise run `ghostwriter engine` and read the error |
| Face not visible | No face in more than `face_missing_limit` of the frames | Run `ghostwriter check`; face the camera, move closer |
| Too dark | The face is darker than `brightness_min` | Add light in front of you |
| No speech heard | The recording stayed below `silence_rms` | Check the microphone in the tray menu |
| Nothing recognised | The model returned no text | Mouth a whole sentence, clearly |
| Copied to clipboard | Focus moved to another window | Paste it yourself with Ctrl+V |
| Transcription failed | The engine returned an error | Run `ghostwriter engine` in a terminal and repeat |

## 3. Engine errors in `/health`

- **Model files are missing:** run `ghostwriter setup`.
- **Not enough GPU memory:** choose FLARE Large in the tray menu, or turn cleanup off.
- **Could not load:** delete the model's folder in the models directory and run setup again; the checksums will catch a damaged file.

## 4. Debug logging

Set `debug_log = true` under `[privacy]` in the settings file. Logs then include transcripts and the cleanup decisions. Turn it off afterwards: without it, logs never contain video, audio or text.
