"""Small CPU vision for UI screenshots (OmniParser v2, ONNX):

- IconDetector: YOLO model that finds clickable elements (icons, buttons, fields), 640x640 input.
- Captioner: Florence-2-base fine-tuned to name icons ("settings", "search", "play button").

Both run in onnxruntime on the CPU, so the GPU stays free for the LLM. Captions are cached by
image hash: toolbar and taskbar icons repeat between screens and are only described once.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from .. import native

log = logging.getLogger("vision")
MODELS = Path(os.environ.get("PCA_VISION_DIR", Path.home() / "Models/OmniParser-onnx"))


def _session(path: Path, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def tiles(w: int, h: int, size: int = 1280, overlap: int = 96) -> list[tuple[int, int, int, int]]:
    """Split a w x h region into tiles of at most `size` px, so small icons stay >= half size."""
    def spans(n):
        if n <= size:
            return [(0, n)]
        k = int(np.ceil((n - overlap) / (size - overlap)))
        step = (n - size) / (k - 1)
        return [(int(round(i * step)), int(round(i * step)) + size) for i in range(k)]
    return [(x0, y0, x1, y1) for y0, y1 in spans(h) for x0, x1 in spans(w)]


class IconDetector:
    SIZE = 640

    def __init__(self, threads: int = 8, conf: float = 0.08, iou: float = 0.5) -> None:
        self.sess = _session(MODELS / "icon_detect/onnx/model.onnx", threads)
        self.conf, self.iou = conf, iou

    def _run(self, img: np.ndarray) -> np.ndarray:
        """img: HxWx3 uint8 RGB. Returns N x 5 (x1,y1,x2,y2,score) in img pixels."""
        x, s = native.letterbox(img, self.SIZE)
        out = self.sess.run(None, {"images": x})[0][0]          # 5 x 8400: cx, cy, w, h, conf
        return native.yolo_decode(out, self.conf, s)

    def detect(self, img: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        h, w = img.shape[:2]
        parts = []
        for x0, y0, x1, y1 in tiles(w, h):
            r = self._run(img[y0:y1, x0:x1])
            r[:, [0, 2]] += x0
            r[:, [1, 3]] += y0
            parts.append(r)
        r = np.concatenate(parts) if parts else np.zeros((0, 5), np.float32)
        if not len(r):
            return []
        keep = native.nms(r, self.iou)
        out = []
        for i in keep:
            x1, y1, x2, y2, sc = r[i]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 >= 6 and y2 - y1 >= 6 and (x2 - x1) * (y2 - y1) < 0.25 * w * h:
                out.append((int(x1), int(y1), int(x2), int(y2), float(sc)))
        return out


class Captioner:
    """Florence-2 (OmniParser icon caption) split into ONNX parts; greedy decoding."""
    PROMPT = "What does the image describe?"      # Florence-2's <CAPTION> task text

    def __init__(self, threads: int = 8, size: int = 256) -> None:
        from tokenizers import Tokenizer
        d = MODELS / "icon_caption"
        self.size = size
        self.vision = _session(d / "onnx/vision_encoder.onnx", threads)
        self.embed = _session(d / "onnx/embed_tokens.onnx", threads)
        self.encoder = _session(d / "onnx/encoder_model.onnx", threads)
        self.decoder = _session(d / "onnx/decoder_model_merged.onnx", threads)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.prompt_ids = np.array(self.tok.encode(self.PROMPT).ids, np.int64)   # adds <s> ... </s>
        self.dec_inputs = [i.name for i in self.decoder.get_inputs()]
        self.n_layers = sum(1 for n in self.dec_inputs if n.endswith(".decoder.key"))
        self.cache: dict[str, str] = {}
        self.lock = threading.Lock()

    def _pixels(self, crops: list[np.ndarray]) -> np.ndarray:
        # 256 px instead of Florence's 768: 0.12 s/icon instead of 0.83 s, captions as good on icons
        return np.stack([native.caption_pixels(c, self.size) for c in crops])

    def _generate(self, crops: list[np.ndarray], max_new: int = 12) -> list[str]:
        B = len(crops)
        img = self.vision.run(None, {"pixel_values": self._pixels(crops)})[0]
        txt = self.embed.run(None, {"input_ids": np.tile(self.prompt_ids, (B, 1))})[0]
        emb = np.concatenate([img, txt], 1)
        enc = self.encoder.run(None, {"inputs_embeds": emb,
                                      "attention_mask": np.ones(emb.shape[:2], np.int64)})[0]
        L = self.n_layers
        past = {}
        for i in range(L):
            for kind in ("decoder", "encoder"):
                for kv in ("key", "value"):
                    past[f"past_key_values.{i}.{kind}.{kv}"] = np.zeros((B, 12, 0, 64), np.float32)
        ids = np.full((B, 1), 2, np.int64)           # decoder_start_token_id
        done = np.zeros(B, bool)
        result = [[] for _ in range(B)]
        enc_past = None
        for step in range(max_new + 1):
            feed = {"encoder_hidden_states": enc,
                    "inputs_embeds": self.embed.run(None, {"input_ids": ids[:, -1:]})[0], **past}
            if "use_cache_branch" in self.dec_inputs:
                feed["use_cache_branch"] = np.array([step > 0])
            outs = self.decoder.run(None, feed)
            names = [o.name for o in self.decoder.get_outputs()]
            logits = outs[0][:, -1]
            if step == 0:
                nxt = np.zeros(B, np.int64)          # forced_bos_token_id = 0
            else:
                nxt = logits.argmax(-1)
                nxt[done] = 1                        # pad
            new_past = {}
            for n, v in zip(names[1:], outs[1:]):
                key = n.replace("present", "past_key_values")
                if ".encoder." in n:
                    if enc_past is None or step == 0:
                        new_past[key] = v
                    continue
                new_past[key] = v
            if step == 0:
                enc_past = {k: v for k, v in new_past.items() if ".encoder." in k}
            past = {**{k: v for k, v in new_past.items() if ".decoder." in k}, **enc_past}
            for b in range(B):
                if not done[b] and step > 0:
                    if nxt[b] == 2:
                        done[b] = True
                    else:
                        result[b].append(int(nxt[b]))
            if done.all():
                break
            ids = np.concatenate([ids, nxt[:, None]], 1)
        return [self.tok.decode(r, skip_special_tokens=True).strip() for r in result]

    @staticmethod
    def key(crop: np.ndarray) -> bytes:
        """Cache key that survives the detector moving a box by a pixel or two between reads:
        a coarse 12x12 thumbnail quantised to 3 bits, plus the rough aspect ratio."""
        import cv2
        h, w = crop.shape[:2]
        thumb = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA) >> 5
        return hashlib.blake2b(thumb.tobytes() + bytes([min(255, round(4 * w / max(h, 1)))]),
                               digest_size=12).digest()

    @staticmethod
    def _tidy(text: str) -> str:
        t = text.strip().rstrip(".")
        for p in ("a ", "an ", "the "):
            if t.lower().startswith(p):
                t = t[len(p):]
        return t[:40]

    def caption(self, crops: list[np.ndarray], batch: int = 8, budget: float | None = None) -> list[str]:
        """Captions for crops ("" = not done yet). With a time budget, crops not reached in time
        are captioned on a background thread, so the next read finds them in the cache."""
        keys = [self.key(c) for c in crops]
        todo, seen = [], set()
        for i, k in enumerate(keys):
            if k not in self.cache and k not in seen:
                todo.append(i)
                seen.add(k)
        t0 = time.time()
        # a background job may hold the models: wait at most the budget, else use what is cached
        if not self.lock.acquire(timeout=-1 if budget is None else budget):
            return [self.cache.get(k, "") for k in keys]
        try:
            for j in range(0, len(todo), batch):
                if budget is not None and time.time() - t0 > budget:
                    rest = [(keys[i], crops[i]) for i in todo[j:]]
                    threading.Thread(target=self._background, args=(rest, batch), daemon=True,
                                     name="caption-bg").start()
                    break
                part = todo[j:j + batch]
                for i, text in zip(part, self._generate([crops[i] for i in part])):
                    self.cache[keys[i]] = self._tidy(text)
        finally:
            self.lock.release()
        return [self.cache.get(k, "") for k in keys]

    def _background(self, rest: list[tuple[bytes, np.ndarray]], batch: int) -> None:
        with self.lock:
            rest = [(k, c) for k, c in rest if k not in self.cache]
            for j in range(0, len(rest), batch):
                part = rest[j:j + batch]
                for (k, _), text in zip(part, self._generate([c for _, c in part])):
                    self.cache[k] = self._tidy(text)
            if len(self.cache) > 5000:
                self.cache.clear()


class Vision:
    """Lazy holder so the models load once, in the background, on first use."""

    def __init__(self, threads: int = 8) -> None:
        self.threads = threads
        self._det: IconDetector | None = None
        self._cap: Captioner | None = None
        self._lock = threading.Lock()

    @staticmethod
    def available() -> bool:
        return (MODELS / "icon_detect/onnx/model.onnx").exists()

    def load(self) -> None:
        with self._lock:
            if self._det is None:
                t = time.time()
                self._det = IconDetector(self.threads)
                if (MODELS / "icon_caption/onnx/vision_encoder.onnx").exists():
                    self._cap = Captioner(self.threads)
                log.info("vision models loaded in %.1fs", time.time() - t)

    def icons(self, img: np.ndarray, text_boxes: list[tuple[int, int, int, int]],
              label=None, max_icons: int = 40, budget: float = 2.5, short: set[int] | None = None,
              fixes: dict[int, str] | None = None) -> list[tuple[tuple[int, int, int, int], str, str]]:
        """Elements in img (RGB array) that OCR did not already cover, as (box, text, kind).
        `label(crop) -> str | None` is tried first (e.g. text recognition for buttons such as "7"
        or "=" that OCR's detector misses); kind is then "text", else "icon" with a caption.
        `short`: indexes of 1-2 character OCR texts. A button holding just one of them is read
        again with `label` (whole-screen OCR confuses lone glyphs, e.g. 9 -> 6); disagreements
        go into `fixes` {text index: better text}."""
        self.load()
        t = time.time()
        found = sorted(self._det.detect(img), key=lambda b: -b[4])
        cover = native.text_cover([f[:4] for f in found], list(text_boxes))
        centres = [((l + r) // 2, (tp + b) // 2) for l, tp, r, b in text_boxes]
        keep = []
        for f, c in zip(found, cover):
            x1, y1, x2, y2 = f[:4]
            if c >= 0.3:                                       # mostly text: OCR has it
                continue
            inside = [j for j, (cx, cy) in enumerate(centres) if x1 <= cx <= x2 and y1 <= cy <= y2]
            if inside:                                         # a button whose label OCR read
                if label and short and fixes is not None and len(inside) == 1 and inside[0] in short:
                    better = label(img[y1:y2, x1:x2])
                    if better:
                        fixes[inside[0]] = better
                continue
            keep.append((x1, y1, x2, y2))
            if len(keep) >= max_icons:
                break
        t_det = time.time() - t
        out: list = [None] * len(keep)
        if label:
            for i, (x1, y1, x2, y2) in enumerate(keep):
                txt = label(img[y1:y2, x1:x2])
                if txt:
                    out[i] = ((x1, y1, x2, y2), txt, "text")
        t_rec = time.time() - t - t_det
        rest = [i for i, o in enumerate(out) if o is None]
        caps = [""] * len(rest)
        if self._cap and rest:
            caps = self._cap.caption([img[keep[i][1]:keep[i][3], keep[i][0]:keep[i][2]] for i in rest],
                                     budget=budget)
        for i, cap in zip(rest, caps):
            out[i] = (keep[i], cap, "icon")
        log.info("vision: %d elements, %d kept (%d read as text), detect %.2fs, read %.2fs, caption %.2fs",
                 len(found), len(keep), len(keep) - len(rest), t_det, t_rec, time.time() - t - t_det - t_rec)
        return out
