import time

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from ghostwriter.engine.cleanup import apply_cleanup, word_edit_ratio
from ghostwriter.engine.wire import decode_crops, decode_wav, encode_crops, encode_wav

words = st.lists(st.sampled_from(["the", "cat", "sat", "on", "a", "mat", "hello", "world", "Ghost"]),
                 max_size=12).map(" ".join)


class ScriptedCleaner:
    name = "scripted"

    def __init__(self, behaviour, output):
        self.behaviour, self.output = behaviour, output

    def clean(self, text):
        if self.behaviour == "raise":
            raise RuntimeError("boom")
        if self.behaviour == "slow":
            time.sleep(0.2)
        return self.output


# ghostwriter Property 5: Cleanup never makes things worse than the raw text
@given(raw=words, output=st.one_of(words, st.just(""), st.text(max_size=40)),
       behaviour=st.sampled_from(["ok", "raise", "slow"]), ratio=st.floats(0, 1))
def test_cleanup_falls_back_to_raw(raw, output, behaviour, ratio):
    """Validates Requirement 5.4."""
    final, cleaned = apply_cleanup(raw, ScriptedCleaner(behaviour, output), ratio, timeout=0.05)
    assert final == raw or word_edit_ratio(raw, final) <= ratio
    if raw.strip():
        assert final.strip()
    if not cleaned:
        assert final == raw


frames = st.integers(1, 6)


# ghostwriter Property 7: Wire round trip
@given(lip=frames.flatmap(lambda t: arrays(np.uint8, (t, 96, 96))), with_face=st.booleans(),
       audio=arrays(np.float32, st.integers(0, 2000), elements=st.floats(-1, 1, width=32)))
def test_wire_round_trip(lip, with_face, audio):
    """Validates Requirements 3.2 and 4.2."""
    face = lip[::-1].copy() if with_face else None
    lip2, face2 = decode_crops(encode_crops(lip, face))
    assert np.array_equal(lip, lip2)
    assert (face2 is None) if face is None else np.array_equal(face, face2)
    back = decode_wav(encode_wav(audio))
    assert back.shape == audio.shape
    assert np.all(np.abs(back - audio) <= 1.0 / 32767 + 1e-6)
