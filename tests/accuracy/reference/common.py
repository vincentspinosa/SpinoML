"""
Shared helpers for the standalone Python references (Proving scientific accuracy §6.2): read a
corpus file exactly as the JavaScript side does (hash checked), and print results as JSON.
"""
import csv
import hashlib
import json
import math
import os
import sys

CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus")


def manifest():
    with open(os.path.join(CORPUS, "manifest.json"), encoding="utf-8") as fh:
        return json.load(fh)


def load(name):
    """Header and rows of a corpus file; raises when its hash differs from the manifest."""
    entry = manifest()["files"][name]
    path = os.path.join(CORPUS, entry["file"])
    with open(path, "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise SystemExit(f"corpus file {entry['file']} changed (hash mismatch)")
    import io
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    return entry, rows[0], rows[1:]


def number(s):
    if s == "":
        return math.nan
    if s == "inf":
        return math.inf
    if s == "-inf":
        return -math.inf
    return float(s)


def column(name, col):
    entry, header, rows = load(name)
    i = header.index(col)
    return [number(r[i]) for r in rows]


def emit(obj):
    """JSON on stdout; NaN → null, ±inf → strings the TS side maps back."""
    def clean(v):
        if isinstance(v, float):
            if math.isnan(v):
                return None
            if math.isinf(v):
                return "inf" if v > 0 else "-inf"
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    json.dump(clean(obj), sys.stdout)
