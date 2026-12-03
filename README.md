# Ghostwriter

Ghostwriter is a free, open-source dictation app that runs on your own computer. Hold a key, dictate, let go, and the text is typed at your cursor in whatever app you are using.

It has two modes, each on its own key:

- **Silent mode** (hold right Ctrl): mouth the words without making a sound. Ghostwriter reads your lips from the webcam.
- **Voice mode** (hold right Alt): speak aloud. Ghostwriter transcribes the microphone.

A local language model can fix small errors before the text is typed. Video, audio and text stay on your computer.

## Requirements

- Windows 10 or 11
- An NVIDIA GPU with a current driver. Silent mode with the best model needs about 25 GB of free GPU memory including cleanup; the lighter silent model needs about 2 GB. Voice mode runs on the CPU.
- Python 3.12
- A webcam and a microphone
- About 30 GB of disk space for the largest setup, or about 4 GB for the lighter one

## Install

```powershell
git clone https://github.com/at-src/ghostwriter
cd ghostwriter
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[engine]"
```

## Set up

```powershell
.venv\Scripts\ghostwriter setup
```

Setup reports your GPU, chooses the silent model that fits it, lists every download with its size and licence, and asks before downloading. It fetches each model's latest files from its repository, and an interrupted download resumes the next time you run setup.

Options: `--modes both|silent|voice` to set up only one mode, `--silent-model flare-large` or `--silent-model flare-llm-large` to choose the lip-reading model yourself, `--voice-model NAME` to use any [onnx-asr](https://github.com/istupakov/onnx-asr) model, `--language CODE` for voice models that take a language (Whisper, Canary), `--no-cleanup` to skip the cleanup model, and `--yes` to download without asking. Without `--yes`, a first run asks these questions on a short start screen, including the key to hold for each mode. Running `ghostwriter app` for the first time shows the same start screen. To change your choices later, use **Change models, modes and keys** in the tray menu, or run `ghostwriter setup --reconfigure`, then restart Ghostwriter.

Voice models you can pick include `nemo-parakeet-tdt-0.6b-v2` (English, the default), `nemo-parakeet-tdt-0.6b-v3` (25 European languages), `nemo-canary-1b-v2`, `onnx-community/whisper-large-v3-turbo` and `whisper-base`.

## Use

```powershell
.venv\Scripts\ghostwriter check    # camera preview: is your face visible and lit well enough?
.venv\Scripts\ghostwriter app      # start dictating
```

`ghostwriter app` starts the recognition engine in the background and shows a tray icon. The first start loads the models, which takes a minute or two.

| To | Do |
|---|---|
| Dictate silently | Hold **right Ctrl**, mouth the words, release |
| Dictate aloud | Hold **right Alt**, speak, release |
| Cancel | Press **Esc** while holding the key |

The text appears at the cursor once you release the key. A small window above the taskbar shows what Ghostwriter is doing, including a live view of your mouth in silent mode.

Tips for silent mode: face the camera, keep your face lit from the front, and mouth whole sentences clearly. Short phrases give the model less context.

### Tray menu

The tray icon lets you choose the silent model, turn cleanup on or off, pick the camera and microphone, open the framing check, change the models, modes and keys, and open the settings file. Clicking the icon opens the framing check.

### Transcribe a file

```powershell
.venv\Scripts\ghostwriter transcribe clip.mp4 --mode silent --raw
.venv\Scripts\ghostwriter transcribe note.wav --mode voice --json
```

## Settings

Settings live in `%LOCALAPPDATA%\Ghostwriter\config.toml`, written by setup with comments for every option: hotkeys, the silent model, recording limits, cleanup, camera and microphone, saving clips and debug logging.

## Privacy

- The engine listens only on `127.0.0.1`. Nothing is uploaded.
- The camera and microphone are read only while you hold a dictation key or the framing check is open.
- Each recording is deleted once it has been transcribed, unless you turn on `save_clips`.
- Logs contain no video, audio or text unless you turn on `debug_log`.
- The network is used only by `ghostwriter setup` to download models.

## Models

| Role | Model | Source | Licence |
|---|---|---|---|
| Silent mode (best) | FLARE-LLM Large: FLARE visual encoder with a Qwen2.5-7B decoder | [krane5555/ghostwriter-flare](https://huggingface.co/krane5555/ghostwriter-flare) and [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) | CC BY-NC 4.0; Qwen: Apache 2.0 |
| Silent mode (lighter) | FLARE Large: FLARE visual encoder with its own decoder | [krane5555/ghostwriter-flare](https://huggingface.co/krane5555/ghostwriter-flare) | CC BY-NC 4.0 |
| Voice mode (default) | NVIDIA Parakeet TDT 0.6B v2 (ONNX) | [istupakov/parakeet-tdt-0.6b-v2-onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) | CC BY 4.0 |
| Voice mode (optional) | Any model [onnx-asr](https://github.com/istupakov/onnx-asr) supports | That model's own repository | That model's own |
| Cleanup | Qwen3-4B-Instruct-2507 | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Apache 2.0 |
| Face landmarks | MediaPipe Face Landmarker | [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Apache 2.0 |

The FLARE models are by Jing-Xuan Zhang, Jianqing Gao, Jia Pan, Yumei Zhang and Lichen Zhang: *Learning Visual Speech Representations via Cross-Modal Distillation and Joint Face-Lip Modeling* ([paper](https://arxiv.org/abs/2610.19559), [code](https://github.com/jxzhanggg/FLARE)). Their weights are licensed for **non-commercial use only**, so Ghostwriter's silent mode may not be used commercially. `src/ghostwriter/engine/flare/` includes two of FLARE's MIT-licensed source files, with their licence in `LICENSE.FLARE`.

## Development

```powershell
.venv\Scripts\python -m pip install -e ".[engine,dev]"
.venv\Scripts\python -m pytest
```

Tests use fake models and need no GPU. Tests marked `gpu` load the real models from the folder in `GHOSTWRITER_MODELS` and are skipped without a CUDA GPU.

## Licence

Ghostwriter's code is MIT-licensed. The models keep their own licences, listed above.
