---
inclusion: always
---

# Structure

Planned layout. Keep this file in step with the real tree.

```
ghostwriter/
├── pyproject.toml
├── README.md
├── LICENSE
├── src/ghostwriter/
│   ├── __main__.py         # python -m ghostwriter
│   ├── cli.py              # subcommands: app, engine, setup, check, transcribe; exit codes
│   ├── config.py           # Config, load_config, save_config, default config text
│   ├── setup_cmd.py        # start screen, GPU report, model downloads
│   ├── console_ui.py       # arrow-key menu and key capture for the setup screen
│   ├── transcribe.py       # the transcribe subcommand: files through the live pipeline
│   ├── models.toml         # every downloadable model: source and licence
│   ├── vision/
│   │   ├── face.py         # FaceTracker (MediaPipe Tasks FaceLandmarker)
│   │   ├── anchors.py      # eye, nose and mouth anchors; interpolation of missing frames
│   │   ├── resample.py     # FrameSample, resampling to 25 fps by timestamp
│   │   ├── crops.py        # CropParams, lip_crops, face_crops
│   │   └── checks.py       # brightness, face size, yaw, framing report
│   ├── engine/
│   │   ├── server.py       # FastAPI app, worker queue, model loading
│   │   ├── wire.py         # npz crops and WAV encoding shared with the app
│   │   ├── models.py       # LipReader, SpeechRecogniser, Cleaner protocols; real and fake models
│   │   ├── cleanup.py      # cleanup prompt, output parsing, edit-ratio guard
│   │   └── flare/          # FLARE inference module (in place; vendored FLARE files under LICENSE.FLARE)
│   └── app/
│       ├── main.py         # run_app: assembles the app; run_check: the framing check window
│       ├── controller.py   # DictationController: the silent and voice pipelines
│       ├── ptt.py          # push-to-talk state machine
│       ├── hotkey_win.py   # pynput listener for Windows
│       ├── camera.py       # Camera, preview, idle release
│       ├── mic.py          # Microphone
│       ├── paste_win.py    # clipboard paste and restore
│       ├── overlay_win.py  # non-activating Tk overlay
│       ├── tray.py         # pystray menu
│       └── engine_client.py# HTTP client and engine autostart
└── tests/
    ├── conftest.py         # Hypothesis profiles, gpu marker
    ├── fixtures/
    ├── unit/
    └── properties/
```

- `models/`, `scratch/`, `.venv/` and `.private/` are not part of the source tree and are gitignored.
