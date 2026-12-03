---
inclusion: always
---

# Tech

## Language and packaging

- Python 3.12, packaged with `pyproject.toml`. One package with an `engine` install extra for the model dependencies.
- The desktop app targets Windows 10 and 11.
- The engine runs on a current PyTorch release with CUDA 12.8 or newer, so that RTX 50-series GPUs are supported.

## Processes

- **App:** hotkeys, camera, microphone, face tracking and crops, overlay, tray icon and text insertion.
- **Engine:** a local HTTP service on `127.0.0.1` that keeps the models loaded and turns recordings into text. The app starts it automatically.

## Models

- **Silent mode:** the user chooses one of two FLARE models. The FLARE code is MIT. The checkpoints are CC BY-NC 4.0.
  - **FLARE-LLM Large:** the FLARE Large visual encoder with a Qwen2.5-7B decoder. Best accuracy, about 17 GB of GPU memory.
  - **FLARE Large:** the same encoder with FLARE's own small Transformer decoder. About 2 GB of GPU memory.
- The FLARE inference module (`ghostwriter.engine.flare`) is in the repository. It runs on current PyTorch without fairseq. The converted checkpoints are hosted in the Ghostwriter model repository on Hugging Face.
- **Voice mode:** any model `onnx-asr` supports, chosen in setup; NVIDIA Parakeet TDT 0.6B v2 (English) by default. Runs on the CPU by default.
- **Cleanup:** Qwen3-4B-Instruct-2507 through `transformers`, optional and on by default.
- **Face landmarks:** MediaPipe Tasks `FaceLandmarker`.
- **Language:** silent mode is English only. Voice mode follows the chosen model: Parakeet v2 is English; Parakeet v3, Canary and Whisper cover other languages, with a language setting for Canary and Whisper.

## Recognition

- Recognition runs on the whole dictation after the user releases the key. It is not streaming.
- All model access goes through one interface per role (lip reader, speech recogniser, cleanup), so a model can be replaced without changing callers.
