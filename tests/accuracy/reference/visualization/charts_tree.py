"""SpinoML's exported tree nodes (32-byte records: feature, left, right, n as int32, threshold, value as float64;
a leaf's NaN first word is null in JSON), shared by the chart references."""
import struct


def nodes_of(flat):
    out = []
    for i in range(0, len(flat), 4):
        if flat[i] is None or isinstance(flat[i], str):  # NaN word: null in a file, "nan" when sent as a number
            out.append((-1, -1, -1, 0.0, float(flat[i + 3])))
            continue
        b = struct.pack("<4d", *[float("nan") if v is None else float(v) for v in flat[i:i + 4]])
        f, l, r, _ = struct.unpack("<4i", b[:16])
        thr, val = struct.unpack("<2d", b[16:])
        out.append((f, l, r, thr, val))
    return out


def walk(nodes, root, x):
    i = root
    while nodes[i][1] >= 0:
        f, l, r, thr, _ = nodes[i]
        i = l if x[f] <= thr else r
    return i
