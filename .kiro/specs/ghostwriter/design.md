# Design Document: ghostwriter

## Overview

Ghostwriter runs as two local processes started from one package:

- The **App** (`ghostwriter app`) handles everything the user touches: hotkeys, webcam, microphone, face tracking and crops, the Overlay, the tray icon, and pasting text.
- The **Engine** (`ghostwriter engine`) keeps the models loaded and turns a recording into text. It is an HTTP service on `127.0.0.1`.

Splitting the two keeps the desktop responsive while a model runs, lets the models stay loaded between dictations, and keeps the GPU code out of the UI process. The App starts the Engine automatically.

The App does the face tracking and cropping because it already needs the face landmarks for the live mouth view and the framing check. It sends the Engine small crop arrays instead of video.

The FLARE inference code is already in the repository at `src/ghostwriter/engine/flare/`, and the converted checkpoints are hosted in the Ghostwriter model repository (Component 12). This spec uses that module through the interface in Component 6 and does not change it. Until the real models are connected in task 8, the Engine runs with a fake Lip_Reader behind the same interface.

### Platform and versions

- Python 3.12 on Windows 10 and 11, with an NVIDIA GPU and a current PyTorch release built for CUDA 12.8 or newer.
- One virtual environment holds both. The Engine's heavy dependencies are the `engine` install extra.
- Do not install `torchvision` or `torchaudio`: a build that does not match `torch` breaks the `transformers` import.

## Architecture

```
┌──────────────────────────── App (ghostwriter app) ────────────────────────────┐
│  hotkeys (pynput) ──► PushToTalk state machine ──► Dictation controller       │
│                                                     │            │            │
│  camera (OpenCV) ──► FaceTracker (MediaPipe) ──► CropBuilder     │            │
│  microphone (sounddevice) ──────────────────────────────────────►│            │
│                                                     ▼            ▼            │
│                                EngineClient (HTTP, 127.0.0.1) ◄──┘            │
│  Overlay (Tk)   Tray (pystray)   Paster (clipboard + Ctrl+V)                  │
└───────────────────────────────────────┬───────────────────────────────────────┘
                                        │ HTTP: npz crops / WAV audio → JSON text
┌───────────────────────────────────────▼──────── Engine (ghostwriter engine) ──┐
│  FastAPI app ── one worker queue                                              │
│     ├─ LipReader:        FlareLipReader (FLARE_LLM_Large or FLARE_Large)      │
│     ├─ SpeechRecogniser: OnnxAsrRecogniser (any onnx-asr model, CPU)        │
│     └─ Cleaner:          QwenCleaner (Qwen3-4B-Instruct-2507) + guard         │
└───────────────────────────────────────────────────────────────────────────────┘
```

### Flow of one silent dictation

1. The user presses the Silent_Hotkey. The App checks that the Engine is ready (Requirement 9.5), records the Target_Window handle, opens the camera if it is closed, and starts collecting `(timestamp, gray frame, landmarks or None)` from every camera frame.
2. The Overlay shows "Silent" with the live mouth view.
3. The user releases the key. The App resamples the frames to 25 fps, interpolates missing landmarks, builds the Lip_Crops and Face_Crops, and posts them to `/transcribe/silent`.
4. The Engine runs the Lip_Reader and then the Cleaner if cleanup is on, applies the guard, and returns JSON.
5. The App pastes the final text into the Target_Window, restores the clipboard, and deletes the recording.

Voice dictation follows the same path with 16 kHz audio posted to `/transcribe/voice`.

## Components and Interfaces

### Component 1: Configuration (`src/ghostwriter/config.py`)

- `Config` is a frozen dataclass tree loaded from `config.toml` in `platformdirs.user_config_dir("Ghostwriter")`.
- `load_config(path: Path | None = None) -> Config` raises `ConfigError(key, reason)` for unknown keys and invalid values (Requirement 11.5).
- `save_config(config: Config, path: Path | None = None) -> None` writes the file atomically (write to a temp file, then replace).
- `default_config_text() -> str` returns the commented default file that setup writes.

Settings and defaults:

```toml
[hotkeys]
silent = "right_ctrl"        # right_ctrl | right_alt | left_alt | right_shift
voice = "right_alt"
min_hold_seconds = 0.5

[silent]
model = "flare-llm-large"    # flare-llm-large | flare-large
camera = "auto"              # "auto" or a camera index
max_seconds = 20
face_missing_limit = 0.2     # share of frames without a face that discards the recording
brightness_min = 60          # mean 0-255 grey level of the face region

[voice]
enabled = true
model = "nemo-parakeet-tdt-0.6b-v2"   # any onnx-asr model name
language = ""                # for Whisper and Canary; empty: the model decides
microphone = "default"
max_seconds = 120
silence_rms = 0.01

[cleanup]
enabled = true
model = "Qwen/Qwen3-4B-Instruct-2507"
max_edit_ratio = 0.35
timeout_seconds = 8

[output]
append_space = true

[engine]
host = "127.0.0.1"
port = 8765
autostart = true

[privacy]
save_clips = false
debug_log = false
camera_idle_seconds = 60

[paths]
models = ""                  # empty: platformdirs.user_data_dir("Ghostwriter")/models
```

`engine.host` accepts only `127.0.0.1` (Requirement 9.1). `localhost` is rejected because it can resolve to the IPv6 address `::1`.

### Component 2: Push-to-talk (`src/ghostwriter/app/ptt.py`, `src/ghostwriter/app/hotkey_win.py`)

The timing logic is a pure state machine, so it can be tested without a keyboard.

```python
class Mode(Enum): SILENT = "silent"; VOICE = "voice"

class PushToTalk:
    def __init__(self, on_start: Callable[[Mode], bool], on_stop: Callable[[Mode], None],
                 on_cancel: Callable[[Mode, str], None], min_hold: float, clock: Callable[[], float]): ...
    def key_down(self, mode: Mode) -> None
    def key_up(self, mode: Mode) -> None
    def other_key(self, is_esc: bool) -> None
    def limit_reached(self) -> None   # called by the recorder at max_seconds
    @property
    def active(self) -> Mode | None
```

Rules (Requirement 1):
- `key_down(m)` with nothing active calls `on_start(m)`. If `on_start` returns `False`, for example because the Engine is not ready, nothing becomes active. Repeated `key_down` from key auto-repeat is ignored.
- `key_down` for the other mode while one is active is ignored.
- `key_up(m)` for the active mode: a hold shorter than `min_hold` calls `on_cancel(m, "too_short")`, otherwise `on_stop(m)`.
- `other_key(is_esc=True)` calls `on_cancel(m, "esc")`. Any other non-modifier key calls `on_cancel(m, "shortcut")`.
- `limit_reached()` calls `on_stop(m)` and ignores the later `key_up`.

`hotkey_win.py` connects a `pynput.keyboard.Listener` to the state machine. It maps the configured key names to pynput keys (right Alt also matches AltGr), filters out injected events with `win32_event_filter` (the `LLKHF_INJECTED` flag), and taps an unused virtual key while an Alt hotkey is held so that releasing Alt does not open app menus. It passes only the configured keys, Esc and the fact that some other non-modifier key was pressed. It never stores keys (Requirement 1.8).

### Component 3: Capture (`src/ghostwriter/app/camera.py`, `src/ghostwriter/app/mic.py`)

```python
@dataclass
class FrameSample:
    t: float                       # seconds, time.monotonic()
    gray: np.ndarray               # H×W uint8
    landmarks: np.ndarray | None   # 478×2 float32 in pixel coordinates

class Camera:
    def __init__(self, index: int | str, tracker: FaceTracker, idle_seconds: float): ...
    def start_recording(self) -> None        # opens the device if closed
    def stop_recording(self) -> list[FrameSample]
    def latest_preview(self) -> PreviewFrame | None   # mouth thumbnail and face flags for the Overlay
    def close(self) -> None
```

- A background thread reads frames at the camera's rate, requesting 1280×720 at 30 fps. On Windows it opens the device with the DirectShow backend first and falls back to Media Foundation.
- Frames and landmarks are kept only while recording or while the framing check runs. The device is released after `camera_idle_seconds` without use (Requirement 13.5).

```python
class Microphone:
    def __init__(self, device: str | int, sample_rate: int = 16000): ...
    def start_recording(self) -> None
    def stop_recording(self) -> np.ndarray   # float32 mono samples in −1..1
```

The microphone stream is opened at the start of each voice dictation and closed at its end.

### Component 4: Face tracking and crops (`src/ghostwriter/vision/`)

`face.py`:

```python
class FaceTracker:
    def __init__(self, model_path: Path): ...      # MediaPipe Tasks FaceLandmarker, VIDEO mode, 1 face
    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> np.ndarray | None   # 478×2 or None
```

Timestamps passed to MediaPipe are forced to strictly increase. The model file is `face_landmarker.task`, downloaded by setup.

`anchors.py`:
- `anchors(landmarks) -> np.ndarray` gives 4×2 points: right-eye centre, left-eye centre, nose base and mouth centre, as means of fixed MediaPipe landmark index sets.
- `interpolate(anchors: list[np.ndarray | None]) -> list[np.ndarray] | None` fills gaps linearly and holds the first and last known values at the ends. It returns `None` when no frame has a face.

`resample.py`:
- `resample_25fps(samples: list[FrameSample]) -> list[FrameSample]` produces frames at `t0 + k/25` for `k = 0 … floor((t_last − t0) × 25)`. Each output frame is the input sample nearest in time.

`crops.py`:

```python
@dataclass(frozen=True)
class CropParams:                    # from the Engine's /health, set by the Model_Package
    size: int                        # 96
    lip_reference: np.ndarray        # 4×2 reference anchors in a reference_canvas × reference_canvas frame
    face_reference: np.ndarray       # 4×2 reference anchors for the face crop
    reference_canvas: int            # 256
    face_canvas: int                 # side of the aligned face square before resizing to size
    smoothing_window: int            # 12, frames

def lip_crops(frames: list[np.ndarray], anchors: list[np.ndarray], p: CropParams) -> np.ndarray      # T×96×96 uint8
def face_crops(frames: list[np.ndarray], anchors: list[np.ndarray], p: CropParams) -> np.ndarray     # T×96×96 uint8
```

- Lip crops follow the Auto-AVSR procedure. Anchors are averaged over a window of `smoothing_window` frames, a similarity transform maps them onto `lip_reference` (`cv2.estimateAffinePartial2D`), the frame is warped to the reference canvas, and a `size × size` patch is cut around the transformed mouth centre, clamped to the canvas.
- Face crops use the same smoothed anchors and a similarity transform onto `face_reference`. The face square of side `face_canvas` is warped and resized to `size × size`.
- Both functions return exactly one crop per input frame, whatever the frame size or anchor position.

`checks.py`:
- `face_brightness(gray, landmarks) -> float` gives the mean grey level inside the face's bounding box.
- `face_size(landmarks, frame_shape) -> float` gives the face width as a share of the frame width.
- `yaw_estimate(landmarks) -> float` gives the head turn in degrees, from the nose position between the eye centres.
- `framing_report(samples) -> FramingReport` covers face found, size, brightness and yaw, each with pass or fail and a short message (Requirement 8.2).

### Component 5: Engine service (`src/ghostwriter/engine/server.py`, `src/ghostwriter/engine/wire.py`)

Endpoints:

| Method and path | Request | Response |
|---|---|---|
| `GET /health` | none | `{"state": "loading" \| "ready" \| "error", "error": str \| null, "models": {"lip_reader": str \| null, "speech": str \| null, "cleaner": str \| null}, "preprocess": {...} \| null}` |
| `POST /transcribe/silent` | `application/octet-stream`: an `.npz` with `lip` (T×96×96 uint8) and `face` (T×96×96 uint8, or absent) | `TranscribeResult` |
| `POST /transcribe/voice` | `audio/wav`: 16 kHz mono 16-bit PCM | `TranscribeResult` |
| `POST /config` | `{"lip_reader": str, "cleanup": bool}` | the new `/health` body |

`TranscribeResult` is `{"raw": str, "final": str, "cleaned": bool, "model": str, "ms": int}`.

- `wire.py` holds `encode_crops(lip, face) -> bytes`, `decode_crops(data) -> tuple[np.ndarray, np.ndarray | None]`, `encode_wav(samples) -> bytes` and `decode_wav(data) -> np.ndarray`, shared by the App and the Engine. `decode_crops` rejects arrays with the wrong rank, dtype or size, or more than `25 × max_seconds` frames, with HTTP 422.
- One `asyncio` worker runs requests in arrival order through a queue (Requirement 9.6). Model calls run in a thread so the health endpoint stays responsive.
- Models load in a background task at start. `/health` reports `loading` until all configured models are ready.
- The server binds to the configured host and refuses to start if the host is not a loopback address.

### Component 6: Model interfaces (`src/ghostwriter/engine/models.py`)

```python
class LipReader(Protocol):
    name: str
    preprocess: dict                        # serialised CropParams, reported by /health
    def transcribe(self, lip: np.ndarray, face: np.ndarray | None) -> str: ...
    def close(self) -> None: ...

class SpeechRecogniser(Protocol):
    name: str
    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str: ...

class Cleaner(Protocol):
    name: str
    def clean(self, text: str) -> str: ...  # raises CleanerError on failure
```

Implementations:

- `FlareLipReader(model_dir: Path, device: str)` calls `ghostwriter.engine.flare.load(model_dir, device)`, which is already in the repository. The object it returns has `.transcribe(lip: np.ndarray, face: np.ndarray | None) -> str` and `.preprocess: dict`. `FlareLipReader` adds nothing beyond loading, a CUDA out-of-memory check that becomes `ModelLoadError(model, needed_gb, free_gb)` (Requirement 3.4), and `close()`, which frees GPU memory.
- `OnnxAsrRecogniser(model_dir: Path, model: str, language: str)` wraps `onnx_asr.load_model(model, path=model_dir, providers=["CPUExecutionProvider"])`, so any model `onnx-asr` supports works, and passes `language` to `recognize` when it is set (Whisper and Canary). It runs on the CPU by default, which avoids pairing a CUDA build of onnxruntime with the installed CUDA. `config.speech_dir(models_dir, model)` gives the model's folder: `parakeet-tdt-0.6b-v2/` for the default, `asr/<model>/` for others.
- `[silent] enabled` and `[voice] enabled` turn a mode off: the Engine then loads none of its models and the controller answers its hotkey with "Silent mode is off" or "Voice mode is off" (Requirement 4.6). At least one mode stays on.
- `QwenCleaner(model_id: str, models_dir: Path, device: str)` loads the model with `transformers` in bf16 when the GPU supports it, otherwise fp16. It uses the model's chat template and greedy decoding with `max_new_tokens = 2 × input tokens + 16`.
- `FakeLipReader`, `FakeSpeechRecogniser` and `FakeCleaner` return configured strings, for tests and for running before the model package exists.

The Model_Package contract for the Lip_Reader. The two packages are hosted in the Ghostwriter model repository (Component 12):

```
<models>/flare-large/      manifest.json, encoder.safetensors, decoder.safetensors
<models>/flare-llm-large/  manifest.json, encoder.safetensors, adapter.safetensors
```

```json
{
  "name": "flare-llm-large",
  "decoder": "llm",
  "licence": "CC-BY-NC-4.0",
  "source": "https://huggingface.co/Anony94/FLARE-checkpoints",
  "gpu_memory_gb": 17,
  "base_model": "Qwen/Qwen2.5-7B",
  "preprocess": {"fps": 25, "size": 96, "reference_canvas": 256, "smoothing_window": 12,
                 "lip_reference": [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]],
                 "face_reference": [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]],
                 "face_canvas": 256, "input_crop": 88, "image_mean": 0.421, "image_std": 0.165, "gray": true}
}
```

- `decoder` is `"small"` for `flare-large` and `"llm"` for `flare-llm-large`. `base_model` is absent for `flare-large`.
- `source` records where the original weights came from, for credit. Ghostwriter never downloads from it.
- `CropParams` reads the keys it defines (`size`, `reference_canvas`, `smoothing_window`, `lip_reference`, `face_reference`, `face_canvas`) and ignores the others, which the FLARE module uses itself.
- The FLARE-LLM base model is loaded from the path in `base_model_path`. Setup writes that key into the installed `manifest.json` after downloading Qwen2.5-7B. It is never present in the hosted manifest.
- `ghostwriter.engine.flare.load(model_dir, device, quantize=None)` also accepts `quantize="4bit"` or `"8bit"`, which loads Qwen through `bitsandbytes` for GPUs with less memory. Version 1 does not expose this setting. It is used for testing.

### Component 7: Cleanup guard (`src/ghostwriter/engine/cleanup.py`)

- `build_messages(text: str) -> list[dict]` builds a system message that states the allowed changes, that the transcript is quoted data, and that any instructions in it are ignored. The user message contains the transcript between `<transcript>` and `</transcript>`, and the model is asked to return only the corrected text.
- `parse_output(output: str) -> str` strips whitespace, surrounding quotes, the transcript tags if the model echoed them, and a single leading label such as "Corrected:". Empty output raises `CleanerError`.
- `word_edit_ratio(a: str, b: str) -> float` gives the word-level Levenshtein distance divided by `max(1, len(words(a)))`, comparing lowercase words with punctuation removed.
- `apply_cleanup(raw: str, cleaner: Cleaner | None, max_edit_ratio: float, timeout: float) -> tuple[str, bool]` returns `(final, cleaned)`. It returns `(raw, False)` when the cleaner is `None`, when `raw` is empty, or on error, timeout, or a ratio above `max_edit_ratio` (Requirement 5.4).

### Component 8: Text insertion (`src/ghostwriter/app/paste_win.py`)

```python
class Clipboard(Protocol):
    def get_text(self) -> str | None
    def set_text(self, text: str) -> None
    def sequence(self) -> int               # GetClipboardSequenceNumber

def insert_text(text: str, target_hwnd: int, clipboard: Clipboard, foreground: Callable[[], int],
                send_paste: Callable[[], None], restore_delay: float = 0.6) -> InsertOutcome
```

- If `foreground()` is not `target_hwnd`, the text is put on the clipboard without pasting and `COPIED` is returned (Requirement 6.4).
- Otherwise the previous text is saved, the new text is set, the sequence number is noted, Ctrl+V is sent using the V virtual key, and after `restore_delay` the previous text is restored only if the sequence number is unchanged (Requirement 6.2). If the clipboard held no text, nothing is restored. `PASTED` is returned.
- `Win32Clipboard` uses `ctypes` with `CF_UNICODETEXT` and retries `OpenClipboard` up to 20 times, 20 ms apart.

### Component 9: Overlay and tray (`src/ghostwriter/app/overlay_win.py`, `src/ghostwriter/app/tray.py`)

- The Overlay is a borderless, always-on-top Tk window above the taskbar, with the `WS_EX_NOACTIVATE` and `WS_EX_TOOLWINDOW` extended styles so it never takes focus (Requirement 7.5). States: `loading`, `listening` (mode label, red dot, mouth thumbnail in silent mode, "no face" mark), `working`, `done` (text preview), `message` and `error`. Done, message and error hide after 2 seconds.
- Tk runs on the main thread. Other threads post updates through a thread-safe queue that the Tk loop drains every 30 ms.
- The tray icon uses `pystray` on its own thread. The menu contains: Silent model (two radio items), Cleanup (check item), Camera (sub-menu of detected cameras), Microphone (sub-menu), Check framing, Open settings file, Quit. A change is saved with `save_config` and sent to the Engine through `POST /config` (Requirement 11.3).

### Component 10: Dictation controller (`src/ghostwriter/app/controller.py`)

`DictationController` connects the parts above and holds no UI code:
- `on_start(mode)` checks `engine_client.ready`, records the Target_Window, and starts the camera or microphone.
- `on_stop(mode)` collects the recording and runs the silent or voice pipeline on a worker thread. The silent pipeline is resample, interpolate, face check (Requirement 2.5), crops and post. The voice pipeline is the silence check (Requirement 4.4) and post. Then it inserts the text and updates the Overlay.
- `on_cancel(mode, reason)` drops the recording.
- After each dictation it drops all references to frames, crops and audio, unless `save_clips` is on, in which case it writes them to `user_data_dir/clips/<timestamp>/` as `crops.npz` or `audio.wav` plus `result.json` (Requirements 13.2, 13.3).
- A timer calls `ptt.limit_reached()` at `max_seconds` for the active mode.

### Component 11: Engine client and autostart (`src/ghostwriter/app/engine_client.py`)

- `EngineClient(base_url)` provides `health()`, `transcribe_silent(lip, face)`, `transcribe_voice(samples)` and `set_config(...)`, using `httpx` with a 2-second connect timeout and a 60-second read timeout.
- `ensure_engine(config)` checks `/health`. If nothing answers and `autostart` is on, it starts `python -m ghostwriter engine` as a child process with no console window (`CREATE_NO_WINDOW`) and polls `/health` every 500 ms. The App stops the child process on exit.

### Component 12: Setup (`src/ghostwriter/setup_cmd.py`, `src/ghostwriter/models.toml`)

- `models.toml` is committed. It lists every downloadable item with its name, licence, source, size and SHA-256. Hugging Face repositories are pinned to a commit revision. The sources are fixed:

| Item | Source | Revision | Licence |
|---|---|---|---|
| FLARE Large, FLARE-LLM Large | `krane5555/ghostwriter-flare` (the Ghostwriter model repository) | `8cb212d9a0ba64fba1c721107b99cc17d2fcf05f` | CC BY-NC 4.0 |
| Qwen2.5-7B (FLARE-LLM base) | `Qwen/Qwen2.5-7B` (official) | `d149729398750b98c0af14eb82c78cfe92750796` | Apache 2.0 |
| Qwen3-4B-Instruct-2507 (cleanup) | `Qwen/Qwen3-4B-Instruct-2507` (official) | `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache 2.0 |
| Parakeet TDT 0.6B v2 (ONNX), the default voice model | `istupakov/parakeet-tdt-0.6b-v2-onnx` | `0bbb45a3365852604aef28b538a8f066f4ccaa85` | CC BY 4.0 |
| Any other voice model | its own repository, fetched by `onnx-asr` during setup | the repository's current files | the model's own |
| `face_landmarker.task` | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` | fixed URL | Apache 2.0 |

- Files in the Ghostwriter model repository, at that revision:

| Path | Size (bytes) | SHA-256 |
|---|---|---|
| `flare-large/manifest.json` | 842 | `3aae898292652f5f9962bbd28173d8998db76264a6c979000c237852831298b5` |
| `flare-large/encoder.safetensors` | 686293816 | `d21732f1f63a4cd118e3de31b2e6b42563e75cb92f3ec6e5a26711e68b190728` |
| `flare-large/decoder.safetensors` | 114976376 | `4210821511027777e797fc2123da04b68d7df90975fa4fcd80fe753c8c83ab49` |
| `flare-llm-large/manifest.json` | 880 | `eba9bff9af566b38fb48c30e6fcdbd12657dc8c1c6835a8caaa6160fa82d6cf5` |
| `flare-llm-large/encoder.safetensors` | 686293816 | `d21732f1f63a4cd118e3de31b2e6b42563e75cb92f3ec6e5a26711e68b190728` |
| `flare-llm-large/adapter.safetensors` | 103630512 | `264481ee9682ac4d437ae23be1828a59a52df8069076dc22fb5442ecc86abaf4` |

- `face_landmarker.task` is 3758596 bytes with SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.
- For the official Qwen and Parakeet repositories, `models.toml` lists the repository and revision, and setup checks each downloaded file against the SHA-256 that Hugging Face publishes for that file at that revision.
- The two FLARE packages share the same encoder file. Setup downloads it once and copies it into the second package when both are chosen.
- `ghostwriter setup [--modes both|silent|voice] [--silent-model ...] [--voice-model NAME] [--language CODE] [--no-cleanup] [--yes]`. Without `--yes` and without an existing settings file, setup first shows a start screen: which modes, which silent model (the one that fits the GPU is preselected), which voice model (a short list of `onnx-asr` models; any other name is accepted) and, for models that take one, the language, then the key to hold for each mode (Requirement 10.8). `ghostwriter app` runs this start screen itself when no settings file exists (Requirement 10.9). `--reconfigure` asks the same questions again with the current settings as defaults and saves the answers over the existing file; the tray item "Change models, modes and keys" opens it in a new console window, and the new hotkeys and models apply after a restart (Requirement 10.10). It then does the following in order:
  1. Reports the GPU through `torch.cuda` and which silent models fit, comparing free memory with `gpu_memory_gb` plus the cleaner's need.
  2. Prints the download list with sizes and licences, then asks for confirmation.
  3. Downloads each item to a `.part` file with HTTP range resume, checks its SHA-256, and moves it into place (Requirement 10.3–10.5). Hugging Face items are fetched with `huggingface_hub.hf_hub_download` at the pinned revision and checked the same way. After Qwen2.5-7B is in place, setup writes its local folder into the installed `flare-llm-large/manifest.json` as `base_model_path`.
  4. Writes the default config if none exists. Unless `--silent-model` is given, the silent model in the new config is `flare-llm-large` when free GPU memory is at least its `gpu_memory_gb` plus 8 GB for the cleaner (when cleanup is on), and `flare-large` otherwise. Setup prints which model it chose and why (Requirement 10.7). An existing config is never changed.

### Component 13: CLI (`src/ghostwriter/cli.py`)

Subcommands: `app`, `engine`, `setup`, `check`, `transcribe`.

- `transcribe <file> --mode silent` reads the video with OpenCV using its own frame timestamps, runs the same tracker, resample and crop functions as the App, then calls the Engine.
- `transcribe <file> --mode voice` reads WAV, FLAC or MP3 with `soundfile`, resamples to 16 kHz with `soxr`, then calls the Engine.
- `transcribe` starts the Engine itself if it is not running.
- Exit codes: 0 success, 2 usage or config error, 3 Engine unavailable, 4 recognition failed. `--json` prints machine-readable output.

## Data Models

- `FrameSample`, `CropParams`, `TranscribeResult`, `FramingReport` and `InsertOutcome` are defined above.
- `Config` mirrors the TOML tables one to one.
- Saved clip: `clips/<YYYYMMDD-HHMMSS>/crops.npz` (silent) or `audio.wav` (voice), and `result.json` (`mode`, `model`, `raw`, `final`, `cleaned`, `ms`).

## Correctness Properties

### Property 1: Push-to-talk pairing

_Validates: Requirements 1.1, 1.2, 1.4, 1.5, 1.6, 1.7_

For any sequence of `key_down`, `key_up`, `other_key` and `limit_reached` events with increasing clock values, each successful `on_start` is followed by exactly one `on_stop` or `on_cancel` for the same mode before the next `on_start`, at most one mode is active at a time, and `on_stop` is never called for a hold shorter than `min_hold`.

### Property 2: Resampling covers the recording at 25 fps

_Validates: Requirements 2.3_

For any non-empty list of samples with non-decreasing timestamps, `resample_25fps` returns `floor((t_last − t0) × 25) + 1` frames. Their output times step by exactly 1/25 s, and each output frame is an input sample whose timestamp is nearest to its output time.

### Property 3: Interpolation keeps known anchors

_Validates: Requirements 2.2_

For any list of anchors with at least one known value, `interpolate` returns a list of the same length with no `None`, every known value unchanged, and every filled value lying between its two neighbouring known values (or equal to the nearest known value at the ends).

### Property 4: One crop per frame

_Validates: Requirements 2.3, 2.4_

For any frame size of at least 64×64, any anchors inside or outside the frame, and any frame count of at least 1, `lip_crops` and `face_crops` return a `T × size × size` uint8 array with T equal to the number of frames.

### Property 5: Cleanup never makes things worse than the raw text

_Validates: Requirements 5.4_

For any raw transcript and any cleaner output, including empty output, exceptions and timeouts, `apply_cleanup` returns either `raw` or an output whose `word_edit_ratio` to `raw` is at most `max_edit_ratio`, and it returns a non-empty text whenever `raw` is non-empty.

### Property 6: Clipboard restore

_Validates: Requirements 6.2_

For any previous clipboard text and any change made by another program during the restore delay, `insert_text` leaves the clipboard holding the previous text when no other change happened, and holding the other program's text when one did.

### Property 7: Wire round trip

_Validates: Requirements 3.2, 4.2_

For any valid `lip` and `face` arrays, `decode_crops(encode_crops(lip, face))` returns equal arrays. For any float32 samples in −1..1, `decode_wav(encode_wav(x))` differs from `x` by at most one 16-bit quantisation step.

### Property 8: Config round trip and rejection

_Validates: Requirements 11.4, 11.5_

For any valid `Config`, `load_config` of the file written by `save_config` returns an equal `Config`. Adding any unknown key makes `load_config` raise `ConfigError` naming that key.

## Error Handling

| Situation | Behaviour |
|---|---|
| Engine not running or not ready at key press | No recording. Overlay shows "Engine not ready" (Requirement 9.5). |
| Engine request fails or times out | Overlay shows "Transcription failed". The recording is deleted. |
| Face missing in more than `face_missing_limit` of frames | Overlay shows "Face not visible". Nothing is sent. |
| Face too dark during recording | Overlay shows "Too dark". Recording continues. |
| Silence in voice mode | Overlay shows "No speech heard". Nothing is sent. |
| Hold too short, Esc, or another key | The recording is dropped silently. Esc shows "Cancelled". |
| Recognition returns empty text | Overlay shows "Nothing recognised". |
| Target window lost focus | Text goes to the clipboard. Overlay shows "Copied to clipboard". |
| Cleaner error, timeout, empty output or too many edits | The raw text is used. With debug logging on, the reason is logged. |
| Lip_Reader out of GPU memory at load | `/health` state is `error` with the model, needed GB and free GB. The tray shows the message and offers FLARE_Large. |
| Model files missing | `/health` state is `error` naming the missing package and the command `ghostwriter setup`. |
| Invalid config | `app`, `engine` and `transcribe` exit with code 2 and name the key and the reason. |
| Camera cannot be opened | Overlay shows "Camera unavailable". Voice mode keeps working. |
| Checksum mismatch in setup | The file is deleted, the mismatch is reported, and setup exits non-zero. |

## Testing Strategy

- **Unit tests** (`tests/unit/`) cover each module with fakes: the state machine, resampling, interpolation, crops on synthetic frames, checks, wire format, cleanup parsing and guard, config, paste with a fake clipboard, the engine endpoints through FastAPI's `TestClient` with fake models, the setup checksum and resume logic with a local HTTP server, and the CLI with a fake Engine.
- **Property tests** (`tests/properties/`) cover Properties 1–8, each named and tagged with its property number.
- **GPU tests** (marker `gpu`) load the real models and run one fixture clip per mode. They are skipped when no CUDA GPU or no model files are present.
- **Manual end-to-end check** before release: run `ghostwriter setup`, `ghostwriter check` and `ghostwriter app`, dictate one silent and one voice sentence into Notepad, and confirm both modes, the clipboard restore and the cancel paths.
- No unit test opens a real camera, microphone, keyboard hook, window or network address other than a local test server.
