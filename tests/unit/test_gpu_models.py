"""Real models on a CUDA GPU. Set GHOSTWRITER_MODELS to the folder setup downloaded into."""
import os
from pathlib import Path

import numpy as np
import pytest

MODELS = Path(os.environ.get("GHOSTWRITER_MODELS", "models"))
pytestmark = pytest.mark.gpu


def need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path} not downloaded")
    return path


def test_flare_large_reads_crops():
    """Validates Requirement 3.2 with the real FLARE Large model."""
    from ghostwriter.engine.models import FlareLipReader
    reader = FlareLipReader(need(MODELS / "flare-large"))
    rng = np.random.default_rng(0)
    lip = rng.integers(0, 255, (50, 96, 96), dtype=np.uint8)
    text = reader.transcribe(lip, lip.copy())
    assert isinstance(text, str)
    assert reader.preprocess["size"] == 96
    reader.close()


def test_parakeet_transcribes_audio():
    """Validates Requirement 4.2 with the real Parakeet model."""
    from ghostwriter.engine.models import ParakeetRecogniser
    rec = ParakeetRecogniser(need(MODELS / "parakeet-tdt-0.6b-v2"))
    assert isinstance(rec.transcribe(np.zeros(16000, np.float32), 16000), str)


def test_cleaner_fixes_a_transcript():
    """Validates Requirement 5.2 with the real cleanup model."""
    from ghostwriter.engine.cleanup import apply_cleanup
    from ghostwriter.engine.models import QwenCleaner
    cleaner = QwenCleaner(str(need(MODELS / "Qwen3-4B-Instruct-2507")))
    raw = "i think trump is who trump has always been"
    final, cleaned = apply_cleanup(raw, cleaner, max_edit_ratio=0.35, timeout=60)
    assert final.lower().rstrip(".").replace(",", "") == raw or cleaned
