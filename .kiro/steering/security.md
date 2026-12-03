---
inclusion: always
---

# Security and privacy

## Secrets

- No keys, tokens or passwords in code, tests, steering, specs, fixtures or `.kiro/settings/mcp.json`. Configuration that needs a secret reads it from an environment variable, and committed examples use placeholders such as `YOUR_API_KEY`.
- `.env`, `.private/`, `models/` and `scratch/` are never committed.
- Never print secret values or the contents of `.env` in logs, output or chat.

## Camera, microphone and text stay on the machine

- Webcam video, microphone audio and transcripts are processed locally. Ghostwriter uploads nothing.
- Camera frames and microphone audio are read and kept only while the user is recording or the framing check is open. The camera device may stay open for a short idle time after a dictation, 60 seconds by default, so that the next dictation starts without delay.
- A recorded clip is deleted as soon as it has been transcribed, unless the user has turned on saving clips for calibration.
- Calibration clips are stored only in the user's local data folder, and the user can delete them from the app.
- Logs never contain video, audio or transcript text unless the user turns on debug logging.

## Network use

- The network is used only to download models the user has asked for.
- Every download comes from a fixed, documented URL and is checked against a published checksum or file size before use. One exception: a voice model other than the default is fetched by `onnx-asr` from that model's own published repository, during setup only.
- The local LLM and any local model server listen only on `127.0.0.1`.

## Typing into other apps

- Ghostwriter types only the final text of a dictation the user started, into the app that had focus when recording started.
- The hotkey listener reacts only to the configured key. It never records or stores other keystrokes.
- If text is pasted through the clipboard, the clipboard's previous text is restored afterwards. Version 1 restores text only; non-text clipboard contents are not restored.

## Model weights and licences

- Third-party weights keep their own licences. Ghostwriter's repository and package contain no weights. The setup step downloads them from the sources listed in `models.toml`.
- The FLARE checkpoints are CC BY-NC 4.0. The converted FLARE packages are hosted separately under the same licence, with credit to the FLARE authors. Base models such as Qwen are downloaded from their official repositories.
- Every model Ghostwriter uses is listed with its source and licence in the docs.
