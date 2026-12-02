---
name: add-a-model
description: Step-by-step procedure for adding or replacing a model in Ghostwriter (lip reader, speech recogniser or cleanup model): packaging it, listing it in models.toml with checksums, wiring it behind its role interface and testing it. Use when adding, upgrading or swapping a model.
---

# Adding a model

Every model sits behind one role interface in `src/ghostwriter/engine/models.py`: `LipReader`, `SpeechRecogniser` or `Cleaner`. Callers never import a model directly, so adding a model touches only the files below.

## 1. Check the licence

Note the model's licence and where its weights come from. Ghostwriter's repository never contains weights. A model whose licence forbids redistribution is downloaded from its own official source; a converted package is hosted only if its licence allows modified copies.

## 2. Package the files

- **Lip reader:** a folder with `manifest.json` (`name`, `decoder`, `licence`, `source`, `gpu_memory_gb`, `preprocess`) and `safetensors` weights. The `preprocess` block must give the crop parameters the model was trained on (`size`, `reference_canvas`, `smoothing_window`, `lip_reference`, `face_reference`, `face_canvas`); the app builds its crops from it.
- **Speech recogniser or cleanup model:** use the official repository as it is, pinned to a commit.

## 3. List it in `src/ghostwriter/models.toml`

- Hosted package: one `[[flare.file]]`-style entry per file with `path`, `size` and `sha256`, under a pinned `revision`.
- Official repository: a `[[repo]]` entry with `repo`, `revision`, `licence`, `dest` and `include` patterns. Setup checks each file against the SHA-256 Hugging Face publishes.
- Compute checksums with `sha256sum` (or `Get-FileHash -Algorithm SHA256`) on the exact files uploaded.

## 4. Wire it in

- Add a class in `engine/models.py` that implements the role's protocol. Load with `local_files_only=True`; the engine makes no network requests.
- Map out-of-memory errors at load to `ModelLoadError(name, reason, needed_gb, free_gb)`.
- Add the model's choice to `config.py` validation and to `ModelFactory` in `engine/server.py`.
- Add it to `plan()` in `setup_cmd.py` if setup should download it.

## 5. Test

- A unit test with a fake of the new class, through the engine endpoints.
- A test marked `gpu` that loads the real files from `GHOSTWRITER_MODELS` and transcribes one input.
- Run `.venv/Scripts/python -m pytest -q`, then the `gpu` tests on a machine with the models.

## 6. Document

Add a row to the models table in `README.md` with the role, model, source and licence.
