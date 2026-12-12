"""Hot paths compiled from Mojo (native/pca_native.mojo -> _pca_native.so), with numpy fallbacks.

Build with native/build.sh. If the .so is missing or fails to load, the same functions run in
numpy/OpenCV, so the assistant works either way; `NATIVE` says which one is in use.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("native")

try:
    from . import _pca_native as _m
    NATIVE = True
except Exception as e:  # missing build, other Python ABI, ...
    _m = None
    NATIVE = False
    log.debug("Mojo native module not loaded (%s); using numpy", e)


def _c(a: np.ndarray, dtype) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=dtype)


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """HxWx3 uint8 RGB -> (1x3xSIZExSIZE float32 in [0,1], scale); pad value 114."""
    h, w = img.shape[:2]
    if _m is not None:
        src = _c(img, np.uint8)
        x = np.empty((1, 3, size, size), np.float32)
        s = _m.letterbox(src.ctypes.data, h, w, x.ctypes.data, size)
        return x, float(s)
    import cv2
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0, s


def yolo_decode(out: np.ndarray, conf: float, scale: float) -> np.ndarray:
    """YOLO output 5 x N (cx, cy, w, h, score) -> M x 5 (x1, y1, x2, y2, score) in source pixels."""
    if _m is not None:
        o = _c(out, np.float32)
        n = o.shape[1]
        b = np.empty((n, 5), np.float32)
        k = _m.yolo_decode(o.ctypes.data, n, float(conf), float(scale), b.ctypes.data)
        return b[:int(k)]
    m = out[4] > conf
    cx, cy, bw, bh, sc = out[:, m]
    b = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) / scale
    return np.concatenate([b, sc[:, None]], 1).astype(np.float32)


def nms(rows: np.ndarray, iou: float) -> list[int]:
    """Greedy non-maximum suppression over M x 5 rows (x1, y1, x2, y2, score). Returns row indexes."""
    order = np.argsort(-rows[:, 4], kind="stable")
    if _m is not None:
        r = _c(rows[order], np.float32)
        keep = np.empty(len(r), np.int64)
        k = _m.nms(r.ctypes.data, len(r), float(iou), keep.ctypes.data)
        return [int(order[i]) for i in keep[:int(k)]]
    boxes = rows[:, :4]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-6) < iou]
    return keep


def text_cover(icons: list, texts: list) -> np.ndarray:
    """Fraction of each icon box (x1, y1, x2, y2) covered by the text boxes (overlaps summed)."""
    if not icons:
        return np.zeros(0, np.float32)
    ic = _c(np.asarray(icons, np.int64).reshape(-1, 4), np.int64)
    tx = _c(np.asarray(texts, np.int64).reshape(-1, 4), np.int64)
    if _m is not None:
        out = np.empty(len(ic), np.float32)
        _m.text_cover(ic.ctypes.data, len(ic), tx.ctypes.data, len(tx), out.ctypes.data)
        return out
    area = ((ic[:, 2] - ic[:, 0]) * (ic[:, 3] - ic[:, 1])).astype(np.float32)
    if not len(tx):
        return np.zeros(len(ic), np.float32)
    ix = np.clip(np.minimum(ic[:, None, 2], tx[None, :, 2]) - np.maximum(ic[:, None, 0], tx[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(ic[:, None, 3], tx[None, :, 3]) - np.maximum(ic[:, None, 1], tx[None, :, 1]), 0, None)
    cov = (ix * iy).sum(1).astype(np.float32)
    return np.where(area > 0, cov / np.maximum(area, 1), 1.0).astype(np.float32)


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def caption_pixels(crop: np.ndarray, size: int) -> np.ndarray:
    """Florence-2 input for one icon crop: 64x64 (as OmniParser does), then size x size,
    ImageNet-normalised, 3 x size x size float32."""
    import cv2
    small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    if _m is not None:
        src = _c(small, np.uint8)
        x = np.empty((3, size, size), np.float32)
        _m.caption_pixels(src.ctypes.data, 64, 64, x.ctypes.data, size)
        return x
    c = cv2.resize(small, (size, size), interpolation=cv2.INTER_LINEAR)
    return ((c.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def audio_level(a: np.ndarray) -> tuple[float, float]:
    """(peak, rms) of a mono float32 buffer."""
    if not len(a):
        return 0.0, 0.0
    if _m is not None:
        x = _c(a.reshape(-1), np.float32)
        peak, rms = _m.audio_level(x.ctypes.data, len(x))
        return float(peak), float(rms)
    x = a.astype(np.float32).reshape(-1)
    return float(np.abs(x).max()), float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
