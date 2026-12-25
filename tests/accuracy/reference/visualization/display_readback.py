"""The exported SVG shows the computed values (Proving scientific accuracy §3.7): every data mark of the SVG that
SpinoML exports (ECharts' server-side SVG tags each mark with its series and data index) is read back into data
units through the axis mapping (two calibration points per series' axes), and returned in the order of the
chart's computed points. ECharts' drawing is taken as correct by design; this checks that what is drawn and
exported is the computed data."""
import json, re, sys

MARK = re.compile(r'<path[^>]*?transform="matrix\(([^)]*)\)"[^>]*?ecmeta_series_index="(\d+)" ecmeta_data_index="(\d+)"')


def one(c):
    marks = {}
    for m in MARK.finditer(c["svg"]):
        a = [float(v) for v in m.group(1).split(",")]
        marks[(int(m.group(2)), int(m.group(3)))] = (a[4], a[5])
    out = []
    for s, i, _, _ in c["expected"]:
        if (s, i) not in marks:
            return [None] * (2 * len(c["expected"]))
        tx, ty = marks[(s, i)]
        ax, ay, px0, py0, bx, by, px1, py1 = c["calibration"][str(s)]
        out += [ax + (tx - px0) * (bx - ax) / (px1 - px0), ay + (ty - py0) * (by - ay) / (py1 - py0)]
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(c) for c in d["cases"]]}))
