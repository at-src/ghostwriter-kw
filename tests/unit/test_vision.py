import numpy as np

from ghostwriter.engine.models import DEFAULT_PREPROCESS
from ghostwriter.vision import anchors as A
from ghostwriter.vision.checks import framing_report, yaw_estimate
from ghostwriter.vision.crops import CropParams, face_crops, lip_crops

P = CropParams.from_dict({**DEFAULT_PREPROCESS, "unused_key": 1})


def synthetic_landmarks(cx=320.0, cy=240.0, scale=1.0, nose_shift=0.0):
    """478 points placed so the anchor groups land on a plausible face."""
    pts = np.tile(np.array([[cx, cy]], np.float32), (478, 1))
    pts[A.RIGHT_EYE] = [cx - 40 * scale, cy - 40 * scale]
    pts[A.LEFT_EYE] = [cx + 40 * scale, cy - 40 * scale]
    pts[A.NOSE_BASE] = [cx + nose_shift * scale, cy]
    pts[A.LIPS] = [cx, cy + 35 * scale]
    pts[0] = [cx - 90 * scale, cy - 110 * scale]
    pts[1] = [cx + 90 * scale, cy + 110 * scale]
    return pts


def test_crop_params_ignore_extra_keys():
    """Validates Requirement 2.4."""
    assert P.size == 96 and P.lip_reference.shape == (4, 2)


def test_lip_crop_is_centred_on_the_mouth():
    """Validates Requirement 2.3: a bright dot at the mouth lands in the middle of the lip crop."""
    lm = synthetic_landmarks()
    frame = np.zeros((480, 640), np.uint8)
    mx, my = lm[A.LIPS].mean(0).astype(int)
    frame[my - 3:my + 4, mx - 3:mx + 4] = 255
    lip = lip_crops([frame], [A.anchors(lm)], P)[0]
    ys, xs = np.nonzero(lip > 128)
    assert abs(xs.mean() - 48) < 6 and abs(ys.mean() - 48) < 6
    face = face_crops([frame], [A.anchors(lm)], P)
    assert face.shape == (1, 96, 96)


def test_framing_report():
    """Validates Requirement 8.2."""
    gray = np.full((480, 640), 120, np.uint8)
    good = framing_report(gray, synthetic_landmarks())
    assert good.ok, [c.message for c in good.checks]
    assert not framing_report(gray, None).ok
    dark = framing_report(np.full((480, 640), 20, np.uint8), synthetic_landmarks())
    assert [c.name for c in dark.checks if not c.ok] == ["light"]
    small = framing_report(gray, synthetic_landmarks(scale=0.3))
    assert "size" in [c.name for c in small.checks if not c.ok]
    assert abs(yaw_estimate(synthetic_landmarks(nose_shift=35))) > 30
