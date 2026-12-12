# Native hot paths for pc-assistant, compiled to a Python extension module (_pca_native.so).
# Arrays are passed as raw addresses of C-contiguous numpy buffers (arr.ctypes.data);
# the Python wrapper in pc_assistant/native.py checks dtypes and shapes before calling.
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

comptime U8 = MutPointer[UInt8, MutUntrackedOrigin]
comptime F32 = MutPointer[Float32, MutUntrackedOrigin]
comptime I64 = MutPointer[Int64, MutUntrackedOrigin]


def u8(a: Int) -> U8:
    return U8(unsafe_from_address=a)


def f32(a: Int) -> F32:
    return F32(unsafe_from_address=a)


def i64(a: Int) -> I64:
    return I64(unsafe_from_address=a)


def _sample(src: U8, h: Int, w: Int, fy: Float32, fx: Float32, c: Int) -> Float32:
    """Bilinear sample of channel c at (fy, fx) in an HxWx3 uint8 image."""
    var y0 = Int(fy)
    var x0 = Int(fx)
    if y0 < 0:
        y0 = 0
    if x0 < 0:
        x0 = 0
    if y0 > h - 1:
        y0 = h - 1
    if x0 > w - 1:
        x0 = w - 1
    var y1 = y0 + 1 if y0 < h - 1 else y0
    var x1 = x0 + 1 if x0 < w - 1 else x0
    var dy = fy - Float32(y0)
    var dx = fx - Float32(x0)
    if dy < 0:
        dy = 0
    if dx < 0:
        dx = 0
    var a = Float32(src[unsafe_offset=(y0 * w + x0) * 3 + c])
    var b = Float32(src[unsafe_offset=(y0 * w + x1) * 3 + c])
    var cc = Float32(src[unsafe_offset=(y1 * w + x0) * 3 + c])
    var d = Float32(src[unsafe_offset=(y1 * w + x1) * 3 + c])
    return (a * (1 - dx) + b * dx) * (1 - dy) + (cc * (1 - dx) + d * dx) * dy


def _area(src: U8, h: Int, w: Int, y0f: Float32, y1f: Float32, x0f: Float32, x1f: Float32, c: Int) -> Float32:
    """Mean of channel c over the source rectangle [y0f,y1f) x [x0f,x1f) (box filter for downscaling)."""
    var ys = Int(y0f)
    var ye = Int(y1f + 0.999)
    var xs = Int(x0f)
    var xe = Int(x1f + 0.999)
    if ye > h:
        ye = h
    if xe > w:
        xe = w
    if ye <= ys:
        ye = ys + 1
    if xe <= xs:
        xe = xs + 1
    var s: Float32 = 0
    for y in range(ys, ye):
        var row = y * w
        for x in range(xs, xe):
            s += Float32(src[unsafe_offset=(row + x) * 3 + c])
    return s / Float32((ye - ys) * (xe - xs))


def _resize_into(src: U8, h: Int, w: Int, dst: F32, size: Int, nh: Int, nw: Int,
                 scale: Float32, m0: Float32, m1: Float32, m2: Float32, s0: Float32, s1: Float32, s2: Float32):
    """Resize HxWx3 uint8 to nh x nw into the top-left of a 3 x size x size float32 CHW plane,
    value = (v * scale - mean[c]) / std[c]. Area filter when shrinking, bilinear when growing."""
    var sy = Float32(h) / Float32(nh)
    var sx = Float32(w) / Float32(nw)
    var plane = size * size
    for y in range(nh):
        for x in range(nw):
            for c in range(3):
                var v: Float32
                if sy > 1 or sx > 1:
                    v = _area(src, h, w, Float32(y) * sy, Float32(y + 1) * sy, Float32(x) * sx, Float32(x + 1) * sx, c)
                else:
                    v = _sample(src, h, w, (Float32(y) + 0.5) * sy - 0.5, (Float32(x) + 0.5) * sx - 0.5, c)
                var mc = m0 if c == 0 else (m1 if c == 1 else m2)
                var sc = s0 if c == 0 else (s1 if c == 1 else s2)
                dst[unsafe_offset=c * plane + y * size + x] = (v * scale - mc) / sc


def letterbox(src_a: PythonObject, h_: PythonObject, w_: PythonObject, dst_a: PythonObject,
              size_: PythonObject) raises -> PythonObject:
    """YOLO input: fit HxWx3 uint8 into size x size (pad 114/255), CHW float32 in [0,1]. Returns the scale."""
    var h = Int(py=h_)
    var w = Int(py=w_)
    var size = Int(py=size_)
    var src = u8(Int(py=src_a))
    var dst = f32(Int(py=dst_a))
    var s = Float32(size) / Float32(max(h, w))
    var nh = max(1, Int(Float32(h) * s + 0.5))
    var nw = max(1, Int(Float32(w) * s + 0.5))
    var pad = Float32(114) / 255
    for i in range(3 * size * size):
        dst[unsafe_offset=i] = pad
    _resize_into(src, h, w, dst, size, nh, nw, Float32(1) / 255, 0, 0, 0, 1, 1, 1)
    return PythonObject(Float64(s))


def caption_pixels(src_a: PythonObject, h_: PythonObject, w_: PythonObject, dst_a: PythonObject,
                   size_: PythonObject) raises -> PythonObject:
    """Florence-2 input for one icon crop: resize to size x size, ImageNet mean/std, CHW float32."""
    var size = Int(py=size_)
    _resize_into(u8(Int(py=src_a)), Int(py=h_), Int(py=w_), f32(Int(py=dst_a)), size, size, size,
                 Float32(1) / 255, 0.485, 0.456, 0.406, 0.229, 0.224, 0.225)
    return PythonObject(None)


def yolo_decode(out_a: PythonObject, n_: PythonObject, conf_: PythonObject, scale_: PythonObject,
                boxes_a: PythonObject) raises -> PythonObject:
    """YOLO head output (5 x n: cx, cy, w, h, score) -> rows x1,y1,x2,y2,score above conf, in source
    pixels. boxes must hold n x 5 float32. Returns the row count."""
    var o = f32(Int(py=out_a))
    var n = Int(py=n_)
    var conf = Float32(Float64(py=conf_))
    var inv = Float32(1) / Float32(Float64(py=scale_))
    var b = f32(Int(py=boxes_a))
    var k = 0
    for i in range(n):
        var sc = o[unsafe_offset=4 * n + i]
        if sc > conf:
            var cx = o[unsafe_offset=i]
            var cy = o[unsafe_offset=n + i]
            var bw = o[unsafe_offset=2 * n + i] / 2
            var bh = o[unsafe_offset=3 * n + i] / 2
            b[unsafe_offset=k * 5] = (cx - bw) * inv
            b[unsafe_offset=k * 5 + 1] = (cy - bh) * inv
            b[unsafe_offset=k * 5 + 2] = (cx + bw) * inv
            b[unsafe_offset=k * 5 + 3] = (cy + bh) * inv
            b[unsafe_offset=k * 5 + 4] = sc
            k += 1
    return PythonObject(k)


def nms(boxes_a: PythonObject, n_: PythonObject, iou_: PythonObject, keep_a: PythonObject) raises -> PythonObject:
    """Greedy NMS over n rows of x1,y1,x2,y2,score (float32), rows pre-sorted by score descending.
    Writes kept row indexes to keep (int64[n]); returns how many."""
    var b = f32(Int(py=boxes_a))
    var n = Int(py=n_)
    var iou = Float32(Float64(py=iou_))
    var keep = i64(Int(py=keep_a))
    var dead = List[Bool](length=n, fill=False)
    var k = 0
    for i in range(n):
        if dead[i]:
            continue
        keep[unsafe_offset=k] = Int64(i)
        k += 1
        var ax1 = b[unsafe_offset=i * 5]
        var ay1 = b[unsafe_offset=i * 5 + 1]
        var ax2 = b[unsafe_offset=i * 5 + 2]
        var ay2 = b[unsafe_offset=i * 5 + 3]
        var aa = (ax2 - ax1) * (ay2 - ay1)
        for j in range(i + 1, n):
            if dead[j]:
                continue
            var ix = min(ax2, b[unsafe_offset=j * 5 + 2]) - max(ax1, b[unsafe_offset=j * 5])
            var iy = min(ay2, b[unsafe_offset=j * 5 + 3]) - max(ay1, b[unsafe_offset=j * 5 + 1])
            if ix <= 0 or iy <= 0:
                continue
            var inter = ix * iy
            var ab = (b[unsafe_offset=j * 5 + 2] - b[unsafe_offset=j * 5]) * (b[unsafe_offset=j * 5 + 3] - b[unsafe_offset=j * 5 + 1])
            if inter / (aa + ab - inter + 1e-6) >= iou:
                dead[j] = True
    return PythonObject(k)


def text_cover(icons_a: PythonObject, n_: PythonObject, text_a: PythonObject, m_: PythonObject,
               out_a: PythonObject) raises -> PythonObject:
    """For n icon boxes and m text boxes (int64 x1,y1,x2,y2 rows): fraction of each icon covered by text."""
    var ic = i64(Int(py=icons_a))
    var tx = i64(Int(py=text_a))
    var n = Int(py=n_)
    var m = Int(py=m_)
    var out = f32(Int(py=out_a))
    for i in range(n):
        var x1 = ic[unsafe_offset=i * 4]
        var y1 = ic[unsafe_offset=i * 4 + 1]
        var x2 = ic[unsafe_offset=i * 4 + 2]
        var y2 = ic[unsafe_offset=i * 4 + 3]
        var area = Float32((x2 - x1) * (y2 - y1))
        var cov: Float32 = 0
        for j in range(m):
            var ix = min(x2, tx[unsafe_offset=j * 4 + 2]) - max(x1, tx[unsafe_offset=j * 4])
            var iy = min(y2, tx[unsafe_offset=j * 4 + 3]) - max(y1, tx[unsafe_offset=j * 4 + 1])
            if ix > 0 and iy > 0:
                cov += Float32(ix * iy)
        out[unsafe_offset=i] = cov / area if area > 0 else 1
    return PythonObject(None)


def audio_level(a_: PythonObject, n_: PythonObject) raises -> PythonObject:
    """Peak and RMS of a float32 mono buffer, for the recorder's speech/silence decisions."""
    var a = f32(Int(py=a_))
    var n = Int(py=n_)
    var peak: Float32 = 0
    var ss: Float64 = 0
    for i in range(n):
        var v = a[unsafe_offset=i]
        var av = v if v >= 0 else -v
        if av > peak:
            peak = av
        ss += Float64(v) * Float64(v)
    var rms = (ss / Float64(max(n, 1))) ** 0.5
    var res = Python.list()
    res.append(PythonObject(Float64(peak)))
    res.append(PythonObject(rms))
    return res


@export
def PyInit__pca_native() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("_pca_native")
        m.def_function[letterbox]("letterbox")
        m.def_function[caption_pixels]("caption_pixels")
        m.def_function[yolo_decode]("yolo_decode")
        m.def_function[nms]("nms")
        m.def_function[text_cover]("text_cover")
        m.def_function[audio_level]("audio_level")
        return m.finalize()
    except e:
        abort(String("_pca_native init failed: ", e))
