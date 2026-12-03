"""One interface per model role, with the real implementations and fakes for tests."""
from __future__ import annotations

import os

from pathlib import Path
from typing import Protocol

import numpy as np

# Models load only from the local models folder; the engine makes no network requests.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


class ModelLoadError(RuntimeError):
    def __init__(self, model: str, reason: str, needed_gb: float | None = None, free_gb: float | None = None):
        msg = f"{model}: {reason}"
        if needed_gb is not None and free_gb is not None:
            msg += f" (needs about {needed_gb:.0f} GB of GPU memory, {free_gb:.1f} GB free)"
        super().__init__(msg)
        self.model, self.needed_gb, self.free_gb = model, needed_gb, free_gb


class CleanerError(RuntimeError):
    pass


class LipReader(Protocol):
    name: str
    preprocess: dict

    def transcribe(self, lip: np.ndarray, face: np.ndarray | None) -> str: ...
    def close(self) -> None: ...


class SpeechRecogniser(Protocol):
    name: str

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str: ...


class Cleaner(Protocol):
    name: str

    def clean(self, text: str) -> str: ...


DEFAULT_PREPROCESS = {
    "fps": 25, "size": 96, "reference_canvas": 256, "smoothing_window": 12, "face_canvas": 256,
    "lip_reference": [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]],
    "face_reference": [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]],
}


# ---------------------------------------------------------------- fakes

class FakeLipReader:
    def __init__(self, text: str = "hello from silent mode", name: str = "fake-lip-reader") -> None:
        self.name, self.text, self.preprocess = name, text, dict(DEFAULT_PREPROCESS)
        self.calls: list[tuple[int, bool]] = []
        self.closed = False

    def transcribe(self, lip, face):
        self.calls.append((len(lip), face is not None))
        return self.text

    def close(self):
        self.closed = True


class FakeSpeechRecogniser:
    def __init__(self, text: str = "hello from voice mode") -> None:
        self.name, self.text = "fake-speech", text
        self.calls: list[int] = []

    def transcribe(self, samples, sample_rate):
        self.calls.append(len(samples))
        return self.text


class FakeCleaner:
    def __init__(self, fn=None) -> None:
        self.name = "fake-cleaner"
        self.fn = fn or (lambda t: t[:1].upper() + t[1:] + ("" if t.endswith(".") else "."))

    def clean(self, text):
        return self.fn(text)


# ---------------------------------------------------------------- real models

def _free_gpu_gb() -> float:
    import torch
    if not torch.cuda.is_available():
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    return free / 1e9


class FlareLipReader:
    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        import json

        model_dir = Path(model_dir)
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.exists():
            raise ModelLoadError(model_dir.name, "model files are missing; run `ghostwriter setup`")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.name = manifest["name"]
        needed = float(manifest.get("gpu_memory_gb", 0))
        try:
            from .flare import load
            # GHOSTWRITER_QUANTIZE=4bit loads the FLARE-LLM base model through bitsandbytes, for testing on
            # GPUs with less memory. Version 1 does not expose it as a setting.
            quantize = os.environ.get("GHOSTWRITER_QUANTIZE") or None
            self._model = load(model_dir, device, quantize=quantize) if quantize else load(model_dir, device)
        except Exception as e:
            if "out of memory" in str(e).lower():
                raise ModelLoadError(self.name, "not enough GPU memory", needed, _free_gpu_gb()) from e
            raise ModelLoadError(self.name, f"could not load: {e}") from e
        self.preprocess = self._model.preprocess

    def transcribe(self, lip, face):
        return self._model.transcribe(lip, face)

    def close(self):
        self._model.close()


class OnnxAsrRecogniser:
    """Any speech model onnx-asr supports, loaded from its local folder (downloaded by setup)."""

    def __init__(self, model_dir: Path, model: str = "nemo-parakeet-tdt-0.6b-v2", language: str = "",
                 providers: list[str] | None = None) -> None:
        import onnx_asr

        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise ModelLoadError(model, "model files are missing; run `ghostwriter setup`")
        self.name, self.language = model, language or None
        try:
            self._model = onnx_asr.load_model(model, str(model_dir), providers=providers or ["CPUExecutionProvider"])
        except Exception as e:
            raise ModelLoadError(model, f"could not load: {e}") from e

    def transcribe(self, samples, sample_rate):
        if len(samples) == 0:
            return ""
        kwargs = {"language": self.language} if self.language else {}
        out = self._model.recognize(np.asarray(samples, dtype=np.float32), sample_rate=sample_rate, **kwargs)
        return str(out).strip()


ParakeetRecogniser = OnnxAsrRecogniser   # the default speech model


class QwenCleaner:
    def __init__(self, model_path: str, device: str = "cuda") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = Path(model_path).name
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        if not torch.cuda.is_available():
            dtype, device = torch.float32, "cpu"
        try:
            self._tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self._model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True,
                                                               device_map={"": device}).eval()
        except Exception as e:
            if "out of memory" in str(e).lower():
                raise ModelLoadError(self.name, "not enough GPU memory", 8, _free_gpu_gb()) from e
            raise ModelLoadError(self.name, f"could not load: {e}") from e
        self._device = device

    def clean(self, text):
        import torch
        from .cleanup import build_messages

        prompt = self._tok.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True)
        ids = self._tok(prompt, return_tensors="pt").to(self._device)
        n_in = ids["input_ids"].shape[1]
        n_text = len(self._tok(text)["input_ids"])
        with torch.no_grad():
            out = self._model.generate(**ids, max_new_tokens=2 * n_text + 16, do_sample=False,
                                       pad_token_id=self._tok.eos_token_id)
        return self._tok.decode(out[0, n_in:], skip_special_tokens=True)
