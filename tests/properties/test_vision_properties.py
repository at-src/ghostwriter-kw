import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from ghostwriter.engine.models import DEFAULT_PREPROCESS
from ghostwriter.vision.anchors import interpolate
from ghostwriter.vision.crops import CropParams, face_crops, lip_crops
from ghostwriter.vision.resample import resample_times

P = CropParams.from_dict(DEFAULT_PREPROCESS)


# ghostwriter Property 2: Resampling covers the recording at 25 fps
@given(gaps=st.lists(st.floats(0, 0.2), min_size=0, max_size=60), t0=st.floats(0, 1000))
def test_resampling(gaps, t0):
    """Validates Requirement 2.3."""
    times = list(t0 + np.cumsum([0.0] + gaps))
    idx = resample_times(times)
    assert len(idx) == int(np.floor((times[-1] - times[0]) * 25 + 1e-9)) + 1
    for k, i in enumerate(idx):
        target = times[0] + k / 25
        best = min(abs(t - target) for t in times)
        assert abs(times[i] - target) <= best + 1e-9


# ghostwriter Property 3: Interpolation keeps known anchors
@given(mask=st.lists(st.booleans(), min_size=1, max_size=40).filter(any),
       seed=st.integers(0, 2**31 - 1))
def test_interpolation(mask, seed):
    """Validates Requirement 2.2."""
    rng = np.random.default_rng(seed)
    vals = [rng.uniform(0, 500, (4, 2)).astype(np.float32) if m else None for m in mask]
    out = interpolate(vals)
    assert len(out) == len(vals) and all(o is not None for o in out)
    known = [i for i, m in enumerate(mask) if m]
    for i in known:
        assert np.array_equal(out[i], vals[i])
    for i, m in enumerate(mask):
        if m:
            continue
        left = max((k for k in known if k < i), default=None)
        right = min((k for k in known if k > i), default=None)
        if left is None or right is None:
            assert np.allclose(out[i], vals[right if left is None else left])
        else:
            lo, hi = np.minimum(vals[left], vals[right]), np.maximum(vals[left], vals[right])
            assert np.all(out[i] >= lo - 1e-3) and np.all(out[i] <= hi + 1e-3)


# ghostwriter Property 4: One crop per frame
@given(h=st.integers(64, 300), w=st.integers(64, 300), t=st.integers(1, 5),
       pts=st.lists(st.tuples(st.floats(-500, 1000), st.floats(-500, 1000)), min_size=4, max_size=4))
def test_one_crop_per_frame(h, w, t, pts):
    """Validates Requirements 2.3 and 2.4."""
    frames = [np.full((h, w), 100, np.uint8)] * t
    anchors = [np.asarray(pts, np.float32)] * t
    for fn in (lip_crops, face_crops):
        out = fn(frames, anchors, P)
        assert out.shape == (t, 96, 96) and out.dtype == np.uint8
