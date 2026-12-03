# Implementation Plan: ghostwriter

## Overview

Build Ghostwriter's App and Engine around fake models first, so every part can be tested without a GPU, then connect the real models. The FLARE inference module `ghostwriter.engine.flare` is already in the repository and is not changed by these tasks; task 8.1 only wraps it. Every Python command runs through `.venv/Scripts/python -m …` on Windows or `.venv/bin/python -m …` elsewhere.

## Tasks

- [x] 1. Project skeleton and configuration
  - [x] 1.1 Create the package and environment
    - `pyproject.toml` for Python 3.12 with the `ghostwriter` console script. Base dependencies: `numpy`, `opencv-python`, `mediapipe`, `pynput`, `pystray`, `pillow`, `sounddevice`, `soundfile`, `soxr`, `httpx`, `platformdirs`. `engine` extra: `torch` (CUDA 12.8 index), `transformers`, `accelerate`, `safetensors`, `einops`, `huggingface_hub`, `onnx-asr`, `onnxruntime`, `fastapi`, `uvicorn`. `quantize` extra: `bitsandbytes`. Do not install `torchvision` or `torchaudio`: a mismatched `torchvision` breaks the `transformers` import. `dev` extra: `pytest`, `hypothesis`
    - Create `.venv`, install with `-e .[engine,dev]`, and check the install with `pip list` and an import of each top-level module
    - Layout as in `.kiro/steering/structure.md`. `tests/conftest.py` with the Hypothesis `fast` and `full` profiles and the `gpu` marker
    - _Requirements: 11.4_
  - [x] 1.2 Implement `config.py`: `Config`, `load_config`, `save_config`, `default_config_text`, `ConfigError`
    - Defaults and validation as in design Component 1, including the loopback-only engine host
    - _Requirements: 11.4, 11.5, 9.1_
  - [x] 1.3 Implement `cli.py` with the `app`, `engine`, `setup`, `check` and `transcribe` subcommands as stubs, plus the exit codes
    - _Requirements: 12.1_
  - [x] 1.4 Write the configuration tests
    - **Property 8: Config round trip and rejection**
    - **Validates: Requirements 11.4, 11.5, 9.1**

- [x] 2. Engine service with fake models
  - [x] 2.1 Implement `engine/wire.py`: `encode_crops`, `decode_crops`, `encode_wav`, `decode_wav`, with the size and shape checks
    - _Requirements: 3.2, 4.2_
  - [x] 2.2 Implement `engine/models.py`: the `LipReader`, `SpeechRecogniser` and `Cleaner` protocols, `ModelLoadError`, and the three fakes
    - _Requirements: 3.1, 3.4_
  - [x] 2.3 Implement `engine/cleanup.py`: `build_messages`, `parse_output`, `word_edit_ratio`, `apply_cleanup`
    - _Requirements: 5.2, 5.3, 5.4, 5.5_
  - [x] 2.4 Implement `engine/server.py`: the four endpoints, the single worker queue, background model loading, the `/config` reload that unloads the old Lip_Reader first, and the refusal of non-loopback hosts
    - _Requirements: 3.2, 3.3, 4.2, 5.2, 5.5, 9.1, 9.2, 9.3, 9.6_
  - [x] 2.5 Write the Engine tests
    - Endpoints through `TestClient` with fakes: health states, silent and voice requests, rejected payloads, queue order, `/config` switching models, cleanup on and off
    - **Property 5: Cleanup never makes things worse than the raw text**
    - **Property 7: Wire round trip**
    - **Validates: Requirements 3.2, 3.3, 4.2, 5.2, 5.4, 5.5, 9.1, 9.3, 9.6**

- [x] 3. Checkpoint: Engine with fakes
  - Run the full suite, fix failures and run it again. Ask the user if questions arise.

- [x] 4. Vision: tracking, resampling and crops
  - [x] 4.1 Implement `vision/face.py` (`FaceTracker` on MediaPipe Tasks `FaceLandmarker`) and `vision/anchors.py` (`anchors`, `interpolate`)
    - _Requirements: 2.2_
  - [x] 4.2 Implement `vision/resample.py` (`resample_25fps`) and `vision/crops.py` (`CropParams`, `lip_crops`, `face_crops`)
    - _Requirements: 2.3, 2.4_
  - [x] 4.3 Implement `vision/checks.py`: `face_brightness`, `face_size`, `yaw_estimate`, `framing_report`
    - _Requirements: 2.5, 8.2, 8.3_
  - [x] 4.4 Write the vision tests
    - Crops on synthetic frames with known anchors. Framing report on synthetic landmarks. The tracker on one small committed synthetic face image, skipped if the landmarker model file is absent
    - **Property 2: Resampling covers the recording at 25 fps**
    - **Property 3: Interpolation keeps known anchors**
    - **Property 4: One crop per frame**
    - **Validates: Requirements 2.2, 2.3, 2.4, 2.5, 8.2**

- [x] 5. Desktop input and output
  - [x] 5.1 Implement `app/ptt.py` (`Mode`, `PushToTalk`) and `app/hotkey_win.py` (pynput listener, key mapping, injected-event filter, Alt mask)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8_
  - [x] 5.2 Implement `app/camera.py` (`Camera`, `FrameSample`, preview, idle release) and `app/mic.py` (`Microphone`)
    - _Requirements: 2.1, 4.1, 13.5_
  - [x] 5.3 Implement `app/paste_win.py`: `Clipboard`, `Win32Clipboard`, `insert_text`, `InsertOutcome`
    - _Requirements: 6.1, 6.2, 6.3, 6.4_
  - [x] 5.4 Write the input and output tests
    - Key mapping and filtering with synthetic pynput events. `insert_text` with a fake clipboard, fake foreground and fake paste
    - **Property 1: Push-to-talk pairing**
    - **Property 6: Clipboard restore**
    - **Validates: Requirements 1.1–1.8, 6.1, 6.2, 6.3, 6.4**

- [x] 6. App assembly
  - [x] 6.1 Implement `app/engine_client.py`: `EngineClient` and `ensure_engine` with autostart and readiness polling
    - _Requirements: 9.4, 9.5_
  - [x] 6.2 Implement `app/controller.py`: `DictationController` with both pipelines, the recording limits, the face and silence checks, empty-text handling, clip deletion and optional clip saving
    - _Requirements: 2.5, 2.6, 4.3, 4.4, 6.5, 13.1, 13.2, 13.3, 13.4_
  - [x] 6.3 Implement `app/overlay_win.py` (non-activating Tk overlay, states, thread-safe update queue) and `app/tray.py` (pystray menu that saves settings and calls `/config`)
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 11.1, 11.2, 11.3_
  - [x] 6.4 Implement the `app` and `check` subcommands, with the framing check as a camera preview window
    - _Requirements: 8.1, 8.2, 8.3, 9.4_
  - [x] 6.5 Write the App tests
    - Controller with a fake camera, microphone, Engine client and inserter: silent success, voice success, face missing, silence, empty text, Engine not ready, cancel, limit stop, clips deleted, clips saved when enabled. `ensure_engine` with a fake process launcher: starts the Engine when nothing answers, waits for `ready`, and does not start a second one when an Engine already answers
    - **Validates: Requirements 2.5, 2.6, 4.3, 4.4, 6.5, 9.4, 9.5, 13.2, 13.3**

- [x] 7. Checkpoint: App with a fake Engine
  - Run the full suite, fix failures and run it again. Run `ghostwriter app` against `ghostwriter engine` with fake models and dictate into Notepad in both modes. Ask the user if questions arise.

- [x] 8. Real models and setup
  - [x] 8.1 Implement `ParakeetRecogniser` and `QwenCleaner` in `engine/models.py`, and `FlareLipReader` over `ghostwriter.engine.flare.load`
    - _Requirements: 3.1, 3.2, 3.4, 4.2, 5.2_
  - [x] 8.2 Write `models.toml` with every model's source and licence, and implement `setup_cmd.py`: GPU report, download list and confirmation, download of each repository's latest files, default config with the silent model chosen from GPU memory
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7_
  - [x] 8.3 Write the setup tests and the GPU tests
    - The face model download against a local HTTP server, the download plan, and the default silent model with a faked free-memory value above and below the threshold. GPU tests (marker `gpu`): one fixture clip per mode through the real models
    - **Validates: Requirements 3.2, 4.2, 10.3, 10.4, 10.5, 10.7**

- [x] 9. Command-line transcription
  - [x] 9.1 Implement `transcribe` for video and audio files through the same vision functions and Engine client, with `--raw` and `--json`
    - _Requirements: 12.1, 12.2, 12.3_
  - [x] 9.2 Write the transcribe tests with a fake Engine and small committed fixture files
    - **Validates: Requirements 12.1, 12.2, 12.3**

- [x] 10. Documentation
  - [x] 10.1 Write `README.md`: what Ghostwriter does, requirements, install, setup, usage, settings, and a models table with each model's source and licence. Write `LICENSE` (MIT)
    - _Requirements: 10.2_

- [x] 11. Checkpoint: full build
  - Run the full suite with `GHOSTWRITER_FULL_TESTS=1`, fix failures and run it again. Run the GPU tests where a GPU is present. Do the manual end-to-end check from the design's testing strategy. Ask the user if questions arise.

- [x] 12. Mode choice and any onnx-asr voice model
  - [x] 12.1 Add `[silent] enabled`, `[voice] enabled`, `[voice] model` and `[voice] language`; load any `onnx-asr` model through `OnnxAsrRecogniser` with the language when set; skip the models of a mode that is off and answer its hotkey with a message
    - _Requirements: 4.5, 4.6_
  - [x] 12.2 Add the setup start screen (modes, silent model, voice model, language), the `--modes`, `--voice-model` and `--language` options, and the download of other voice models through `onnx-asr`
    - _Requirements: 10.8, 4.5_
  - [x] 12.3 Write the tests: the start screen choices, the download plan per mode, modes off in the Engine and the controller, and the language passed to the recogniser
    - **Validates: Requirements 4.5, 4.6, 10.8**
  - [x] 12.4 Ask for the hotkeys on the start screen, run the start screen on the first `ghostwriter app`, and add `setup --reconfigure` with the tray item "Change models, modes and keys", tested with a reconfigure run
    - _Requirements: 10.8, 10.9, 10.10_
  - [x] 12.5 Fetch each repository's latest files instead of pinned revisions and checksums, so models can be updated in their repositories; add the setup key (Ctrl+Alt+G by default) that opens the start screen again
    - _Requirements: 1.8, 10.3, 10.4, 10.5, 10.10_
  - [x] 12.6 Make the setup screen an arrow-key menu with a hint per choice, accept language names or codes with Enter for automatic, set keys by pressing them, and save the answers before downloading
    - _Requirements: 10.8_
## Notes

- Decisions during the run follow "Decisions during a run" in `.kiro/steering/orchestration.md`: small gaps are decided and recorded, and the run stops only at the checkpoints and for the cases listed there.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "1.3", "2.1", "2.2", "2.3", "4.1", "4.2", "4.3", "5.1", "5.3"] },
    { "id": 2, "tasks": ["1.4", "2.4", "4.4", "5.2", "5.4"] },
    { "id": 3, "tasks": ["2.5", "6.1"] },
    { "id": 4, "tasks": ["3"] },
    { "id": 5, "tasks": ["6.2", "6.3"] },
    { "id": 6, "tasks": ["6.4", "6.5"] },
    { "id": 7, "tasks": ["7"] },
    { "id": 8, "tasks": ["8.1", "8.2"] },
    { "id": 9, "tasks": ["8.3", "9.1"] },
    { "id": 10, "tasks": ["9.2", "10.1"] },
    { "id": 11, "tasks": ["11"] },
    { "id": 12, "tasks": ["12.1", "12.2"] },
    { "id": 13, "tasks": ["12.3", "12.4", "12.5", "12.6"] }
  ]
}
```
