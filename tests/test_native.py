"""The Mojo module (if built) and the numpy fallback must agree."""
import numpy as np
import pytest

from pc_assistant import native as N


def _both(fn, *a):
    m = N._m
    r1 = fn(*a)
    N._m = None
    try:
        r2 = fn(*a)
    finally:
        N._m = m
    return r1, r2


needs_native = pytest.mark.skipif(not N.NATIVE, reason="Mojo module not built (native/build.sh)")
rng = np.random.default_rng(0)


@needs_native
def test_letterbox():
    img = rng.integers(0, 255, (300, 500, 3), np.uint8)
    (a, s1), (b, s2) = _both(N.letterbox, img, 640)
    assert a.shape == b.shape == (1, 3, 640, 640) and abs(s1 - s2) < 1e-6
    assert np.abs(a - b).mean() < 0.01


@needs_native
def test_decode_nms_cover():
    out = (rng.random((5, 2000)) * 640).astype(np.float32)
    out[4] = rng.random(2000)
    a, b = _both(N.yolo_decode, out, 0.3, 0.5)
    assert np.allclose(a, b)
    rows = a[:500].copy()
    rows[:, 2:4] = rows[:, :2] + rng.random((500, 2)).astype(np.float32) * 100
    k1, k2 = _both(N.nms, rows, 0.5)
    assert k1 == k2
    ic = [(0, 0, 10, 10), (20, 20, 40, 40), (5, 5, 6, 6)]
    tx = [(0, 0, 5, 10), (30, 30, 50, 50)]
    c1, c2 = _both(N.text_cover, ic, tx)
    assert np.allclose(c1, c2) and np.allclose(c1, [0.5, 0.25, 0.0])


@needs_native
def test_caption_pixels_and_audio():
    crop = rng.integers(0, 255, (30, 50, 3), np.uint8)
    a, b = _both(N.caption_pixels, crop, 256)
    assert a.shape == (3, 256, 256) and np.abs(a - b).mean() < 0.02
    x = rng.standard_normal(8000).astype(np.float32)
    (p1, r1), (p2, r2) = _both(N.audio_level, x)
    assert abs(p1 - p2) < 1e-6 and abs(r1 - r2) < 1e-6
