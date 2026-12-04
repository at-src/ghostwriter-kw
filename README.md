<p align="center"><img src="docs/images/logo.png" alt="Ghostwriter" width="320"></p>

# Ghostwriter

Ghostwriter is a free, open-source dictation app that runs on your own computer. Hold a key, dictate, let go, and the text is typed at your cursor in whatever app you are using: an editor, a terminal, a browser or a chat window.

It has two modes, each on its own key:

- **Silent mode** (hold right Ctrl): mouth the words without making a sound. Ghostwriter reads your lips from the webcam.
- **Voice mode** (hold right Alt): speak aloud, or whisper. Ghostwriter transcribes the microphone.

A local language model can fix small errors before the text is typed. Video, audio and text never leave your computer, and no extra hardware is needed: a webcam and a microphone are enough.

## Who it's for

Voice dictation saves time, but only where you can talk out loud. Ghostwriter works where you can't:

- **Shared quiet places:** libraries, open offices, classrooms, trains and hospital wards.
- **At home at night:** next to a sleeping partner or a baby.
- **Loud places:** a busy cafe or a street, where noise ruins speech recognition but your lips read the same.
- **When your voice is gone:** after voice strain, a sore throat or laryngitis, you can still dictate by mouthing.
- **Private notes:** dictate without anyone around you hearing what you write.
- **Everyone else:** voice mode is a fast, local dictation app for the times you can speak.

<p align="center"><img src="docs/images/text-at-cursor.png" alt="Text dictated with Ghostwriter in Notepad, with the pill showing the controls" width="560"></p>
<p align="center"><em>The text lands at the cursor in the app that had focus. Hover over the pill to see the controls.</em></p>

## How it works

```mermaid
flowchart LR
    K[Hold a key] --> C{Mode}
    C -->|silent| CAM[Webcam frames + face landmarks]
    CAM --> CR[25 fps lip and face crops]
    CR --> LR[Lip reader: FLARE]
    C -->|voice| MIC[Microphone, 16 kHz]
    MIC --> SR[Speech recogniser: Parakeet or another model]
    LR --> CL[Optional cleanup: Qwen3-4B]
    SR --> CL
    CL --> P[Paste at the cursor, clipboard restored]
```

Ghostwriter runs as two local processes started from one package:

| Process | What it does |
|---|---|
| App (`ghostwriter app`) | Hotkeys, webcam, microphone, face tracking and crops, the on-screen pill, the tray icon, and typing the text. |
| Engine (`ghostwriter engine`) | A local HTTP service on `127.0.0.1` that keeps the models loaded and turns a recording into text. The app starts it. |

The app sends the engine small crop arrays, never video. Each model sits behind one interface per role (lip reader, speech recogniser, cleanup), so a model can be replaced without changing the rest.

### The parts (`src/ghostwriter/`)

- `vision/`: MediaPipe face landmarks, resampling to 25 frames per second by timestamp, lip and face crops aligned to a reference face, and the framing checks (face found, size, light, head turn).
- `engine/`: the FastAPI service with one worker queue, the model interfaces and their implementations, the wire format, and the cleanup guard that keeps the raw text when the cleanup model changes too much.
- `engine/flare/`: FLARE lip reading on current PyTorch without fairseq, for both FLARE Large and FLARE-LLM Large.
- `app/`: the push-to-talk state machine, the Windows hotkey hook, camera and microphone capture, clipboard paste and restore, the pill, the tray menu and the dictation controller.
- `setup_cmd.py`, `console_ui.py`: the start screen and the model downloads.

## Requirements

- Windows 10 or 11
- An NVIDIA GPU with a current driver. FLARE-LLM Large needs about 17 GB of GPU memory, plus about 8 GB with cleanup on; FLARE Large needs about 2 GB. Voice mode runs on the CPU.
- Python 3.12
- A webcam and a microphone
- About 30 GB of disk space for the largest setup, or about 4 GB for the lighter one

## Install

```powershell
git clone https://github.com/at-src/ghostwriter-kw
cd ghostwriter-kw
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[engine]"
```

## First start

```powershell
.venv\Scripts\ghostwriter app
```

The first start opens a short setup screen. Move with the arrow keys and press Enter:

1. **Modes:** silent and voice, silent only, or voice only.
2. **Silent model:** FLARE-LLM Large for the best accuracy on a powerful PC, or FLARE Large for moderate PCs. The one that fits your GPU is preselected.
3. **Voice model:** Parakeet v2 (English, fast and accurate), Parakeet v3, Canary, Whisper, or another model by name. Whisper and Canary also ask for a language, as a code or a name; Enter leaves it automatic.
4. **Keys:** keep right Ctrl and right Alt, or press the keys you want.

Ghostwriter then downloads only what the chosen modes need and starts. The answers are kept. Press **Ctrl+Alt+G**, or choose **Change models, modes and keys** in the tray menu, to open the setup screen again.

## Use

| To | Do |
|---|---|
| Dictate silently | Hold **right Ctrl**, mouth the words, release |
| Dictate aloud | Hold **right Alt**, speak or whisper, release |
| Discard a recording and turn the camera off | Press **Esc** |
| Change models, modes or keys | Press **Ctrl+Alt+G** |

A small pill above the taskbar shows what Ghostwriter is doing. Hover over it to see the keys. While you hold the silent key it shows your mouth, then "Transcribing", then the text.

Tips for silent mode: face the camera, keep your face lit from the front, and mouth whole sentences clearly. Short phrases give the model less context.

### Tray menu

Right-click the tray icon to choose the silent model, turn cleanup on or off, pick the camera and microphone, open the framing check, change the models, modes and keys, open the settings file, or quit.

## Commands

| Command | What it does |
|---|---|
| `app` | Runs the desktop app. On the first start, runs the setup screen first. |
| `setup` | Runs the setup screen and downloads the models. `--modes`, `--silent-model`, `--voice-model NAME`, `--language CODE`, `--no-cleanup`, `--yes`, `--reconfigure`. |
| `check` | Opens a camera preview with the framing checks. |
| `transcribe <file> --mode silent\|voice` | Runs a video or audio file through the same path as a live dictation. `--raw` and `--json`. |
| `engine` | Runs the recognition engine in the foreground. |

Settings live in `%LOCALAPPDATA%\Ghostwriter\config.toml`, with a comment for every option.

## Testing

```powershell
.venv\Scripts\python -m pip install -e ".[engine,dev]"
.venv\Scripts\python -m pytest
```

- **Property-based tests** (`tests/properties/`, Hypothesis). One test per correctness property in the design, with generated inputs; a failing input is shrunk to the smallest one that still fails.
  - Property 1, push-to-talk pairing: for any sequence of key presses, releases, Esc and time limits, every recording that starts ends exactly once, and a hold shorter than the minimum is never transcribed.
  - Property 2, resampling: any timestamped recording gives exactly one frame per 1/25 s, each the nearest real frame.
  - Property 3, interpolation: frames without a face are filled between the known ones, and known frames never change.
  - Property 4, crops: any frame size and any face position give exactly one 96×96 lip crop and one face crop per frame.
  - Property 5, cleanup: whatever the cleanup model returns, including nothing, errors and timeouts, the typed text is the raw text or a close correction of it.
  - Property 6, clipboard: the clipboard's previous text comes back after a paste, unless another program copied something in the meantime.
  - Property 7, wire format: crops and audio survive the trip from the app to the engine.
  - Property 8, settings: any valid settings file reads back the same, and an unknown key is rejected by name.
- **Unit tests** for the engine endpoints with fake models, the dictation controller, the hotkey mapping, paste, setup and file transcription.
- **GPU tests** (marker `gpu`) load the real models from the folder in `GHOSTWRITER_MODELS` and are skipped without a CUDA GPU.

The tests use fake models and need no GPU, camera or microphone.

## Built with Kiro

Ghostwriter was built with Kiro CLI, spec first. Everything Kiro used is in [`.kiro/`](.kiro/).

### Spec

`.kiro/specs/ghostwriter`: requirements, a design and a task list, written requirements first.

- 13 requirements with 71 acceptance criteria, covering the hotkeys, both modes, cleanup, text insertion, the pill, the engine, setup, the tray and privacy.
- A design with 13 components, their interfaces, error handling and 8 correctness properties, each naming the requirements it checks.
- 12 top-level tasks, all complete, with a dependency graph for running tasks in parallel.

Each task names the requirements it meets, and is ticked in the commit that implements it, so the history shows when each part of the spec landed. A finding during the build that needed a spec change went back into the spec before the build continued.

### Property-based testing

Ghostwriter uses Kiro's property-based testing. The design states 8 correctness properties, each with the requirements it validates, and each property has a Hypothesis test that generates inputs to try to break it, from push-to-talk pairing and 25 fps resampling to the cleanup guard and clipboard restore. The `tests-after-task` hook runs them with the full suite at every checkpoint.

### Steering

Nine steering files in `.kiro/steering/`:

| File | What it sets |
|---|---|
| `product.md` | What Ghostwriter is, its two modes and its principles. Always included. |
| `tech.md`, `structure.md` | The stack, the two processes, the models and where code lives. Always included. |
| `security.md` | Camera, microphone and text stay on the machine; network use; typing into other apps; model licences. Always included. |
| `working-rules.md`, `orchestration.md` | How changes are made, and how the build runs with an orchestrator and sub-agents. Always included. |
| `testing.md` | Test types, fakes for models and devices, and how much testing each change needs. Included for test files. |
| `desktop.md` | Focus, keyboard, clipboard, threads and devices on Windows. Included for the app code. |
| `model-prompts.md` | What the cleanup model sees and may change. Included when prompts are in play. |

### Sub-agents and the orchestrator

The build ran as an orchestrator with sub-agents (`orchestration.md`). The orchestrator reads the spec, splits a top-level task into batches and writes each sub-agent a short brief: the files to touch, the signatures, the behaviour with edge cases, the requirement numbers and the tests to write. Sub-agents build from the brief only and report back in a few lines. Small details the spec leaves open are decided and recorded in the commit, so a run stops only at its checkpoints.

### Custom agents

In `.kiro/agents/`:

- `reviewer`: read-only. Checks a finished part against the spec and steering, with file and line references.
- `privacy-checker`: read-only. Checks that nothing is uploaded, devices are read only while recording, recordings are deleted and logs hold no text.

### Hooks

In `.kiro/hooks/`:

- `guard-shell`: before any tool call, blocks shell commands that install outside `.venv`, upgrade the global pip, force-push, hard-reset, delete recursively or print `.env`.
- `tests-after-task`: when a spec checkpoint completes, runs the full test suite and adds the summary to the context.
- `vision-tests`: when crop or tracking code is saved, runs the vision unit and property tests.
- `models-manifest`: when the model list is saved, checks every entry and keeps the README models table in step.

### Skills

In `.kiro/skills/`: `add-a-model`, for adding or replacing a lip reader, speech recogniser or cleanup model, and `run-and-debug`, for running each part on its own and what to do for each message the app shows.

## Privacy

- The engine listens only on `127.0.0.1`. Nothing is uploaded.
- The camera and microphone are read only while you hold a dictation key or the framing check is open. Esc turns the camera off at once.
- Each recording is deleted once it has been transcribed, unless you turn on `save_clips`.
- Logs contain no video, audio or text unless you turn on `debug_log`.
- The network is used only by setup, to download models.

## Models

| Role | Model | Source | Licence |
|---|---|---|---|
| Silent mode (best) | FLARE-LLM Large: FLARE visual encoder with a Qwen2.5-7B decoder | [krane5555/ghostwriter-flare](https://huggingface.co/krane5555/ghostwriter-flare) and [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) | CC BY-NC 4.0; Qwen: Apache 2.0 |
| Silent mode (lighter) | FLARE Large: FLARE visual encoder with its own decoder | [krane5555/ghostwriter-flare](https://huggingface.co/krane5555/ghostwriter-flare) | CC BY-NC 4.0 |
| Voice mode (default) | NVIDIA Parakeet TDT 0.6B v2 (ONNX) | [istupakov/parakeet-tdt-0.6b-v2-onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) | CC BY 4.0 |
| Voice mode (optional) | Parakeet v3, Canary, Whisper or another model [onnx-asr](https://github.com/istupakov/onnx-asr) supports | That model's own repository | That model's own |
| Cleanup | Qwen3-4B-Instruct-2507 | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Apache 2.0 |
| Face landmarks | MediaPipe Face Landmarker | [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Apache 2.0 |

The FLARE models are by Jing-Xuan Zhang, Jianqing Gao, Jia Pan, Yumei Zhang and Lichen Zhang: *Learning Visual Speech Representations via Cross-Modal Distillation and Joint Face-Lip Modeling* ([paper](https://arxiv.org/abs/2610.19559), [code](https://github.com/jxzhanggg/FLARE)). Their weights are licensed for **non-commercial use only**, so Ghostwriter's silent mode may not be used commercially. `src/ghostwriter/engine/flare/` includes two of FLARE's MIT-licensed source files, with their licence in `LICENSE.FLARE`.

## Limits

- Silent mode reads English only. Voice mode follows the chosen model.
- Lip reading is less accurate than speech recognition, especially for short phrases and quiet mouthing. Whole sentences, front light and clear mouthing help most.
- Silent mode needs an NVIDIA GPU. Voice mode runs on the CPU.
- The desktop app targets Windows.
- Recognition runs on the whole dictation after the key is released; it does not stream words while you speak.

## Licence

Ghostwriter's code is [MIT](LICENSE)-licensed. The models keep their own licences, listed above.
