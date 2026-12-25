#!/usr/bin/env python3
"""
F-25 foreign research export materializer + reload parity for classical
linear-form regressors: LinearRegression, Ridge, Lasso, ElasticNet.

Reads a SpinoML linear foreign payload JSON, writes onnx / skops / joblib,
reloads each, and checks predictions against the Wasm reference (if provided)
or against a fresh sklearn predict on the same coefficients.

Never used for SpinoML *import* — pickle/joblib/skops are refused on load (F-25).
Never ``import pickle``.

Usage:
  python3 tests/accuracy/reference/models/foreign-export/materialize_and_parity.py \\
    --payload path/to/payload.json \\
    --outdir path/to/out \\
    --formats onnx,skops,joblib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from skops.io import dump as skops_dump
from skops.io import load as skops_load


def build_estimator(payload: dict):
    coef = np.asarray(payload["coef"], dtype=np.float64)
    intercept = float(payload["intercept"])
    algo = payload["algorithmId"]
    fit_intercept = bool(payload.get("fitIntercept", True))
    if algo == "ridge":
        est = Ridge(
            alpha=float(payload.get("alpha", 1.0)),
            fit_intercept=fit_intercept,
        )
    elif algo == "lasso":
        est = Lasso(
            alpha=float(payload.get("alpha", 1.0)),
            fit_intercept=fit_intercept,
        )
    elif algo == "elastic_net":
        est = ElasticNet(
            alpha=float(payload.get("alpha", 1.0)),
            l1_ratio=float(payload.get("l1Ratio", 0.5)),
            fit_intercept=fit_intercept,
        )
    elif algo == "linear_regression":
        est = LinearRegression(fit_intercept=fit_intercept)
    else:
        raise SystemExit(f"Unsupported algorithmId: {algo}")
    # Bypass fit: inject SpinoML coefficients (research interchange).
    est.coef_ = coef.copy()
    est.intercept_ = np.float64(intercept)
    est.n_features_in_ = coef.shape[0]
    if payload.get("featureNames"):
        est.feature_names_in_ = np.asarray(payload["featureNames"], dtype=object)
    return est


def write_onnx(path: Path, coef: np.ndarray, intercept: float) -> None:
    """y = X @ coef + intercept  (binary64 MatMul + Add)."""
    n = int(coef.shape[0])
    w = coef.reshape(n, 1).astype(np.float64)
    b = np.asarray([intercept], dtype=np.float64)
    w_init = numpy_helper.from_array(w, name="W")
    b_init = numpy_helper.from_array(b, name="B")
    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["XW"]),
        helper.make_node("Add", ["XW", "B"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "spinoml_linear",
        [
            helper.make_tensor_value_info(
                "X", TensorProto.DOUBLE, ["batch", n]
            )
        ],
        [helper.make_tensor_value_info("Y", TensorProto.DOUBLE, ["batch", 1])],
        [w_init, b_init],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="spinoml-foreign-export",
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def predict_onnx(path: Path, X: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    out = sess.run(None, {"X": X.astype(np.float64)})[0]
    return np.asarray(out, dtype=np.float64).reshape(-1)


def close(a: np.ndarray, b: np.ndarray, abs_tol=1e-9, rel_tol=1e-9) -> None:
    if a.shape != b.shape:
        raise AssertionError(f"shape {a.shape} != {b.shape}")
    diff = np.max(np.abs(a - b))
    scale = np.max(np.abs(b)) + abs_tol
    if diff > abs_tol + rel_tol * scale:
        raise AssertionError(f"max abs diff {diff} exceeds tolerance")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument(
        "--formats",
        default="onnx,skops,joblib",
        help="Comma-separated: onnx,skops,joblib",
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    if payload.get("kind") != "spinoml-foreign-linear":
        raise SystemExit("Not a spinoml-foreign-linear payload")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]

    est = build_estimator(payload)
    n = len(payload["coef"])
    if payload.get("parityX") is not None:
        X = np.asarray(payload["parityX"], dtype=np.float64).reshape(-1, n)
    else:
        # Deterministic parity matrix
        X = np.arange(n * 5, dtype=np.float64).reshape(5, n) / 10.0
    ref = None
    if payload.get("referencePredictions") is not None:
        ref = np.asarray(payload["referencePredictions"], dtype=np.float64)
    else:
        ref = est.predict(X).astype(np.float64)

    report = {"formats": {}, "ok": True}
    stem = payload["algorithmId"]

    if "onnx" in formats:
        onnx_path = outdir / f"{stem}.onnx"
        write_onnx(onnx_path, est.coef_, float(est.intercept_))
        pred = predict_onnx(onnx_path, X)
        close(pred, ref)
        # Round-trip reload
        pred2 = predict_onnx(onnx_path, X)
        close(pred2, ref)
        report["formats"]["onnx"] = {
            "path": str(onnx_path),
            "parity": "pass",
            "n": int(X.shape[0]),
        }

    if "skops" in formats:
        skops_path = outdir / f"{stem}.skops"
        skops_dump(est, skops_path)
        loaded = skops_load(skops_path, trusted=["numpy.*", "sklearn.*"])
        pred = np.asarray(loaded.predict(X), dtype=np.float64)
        close(pred, ref)
        report["formats"]["skops"] = {
            "path": str(skops_path),
            "parity": "pass",
            "n": int(X.shape[0]),
        }

    if "joblib" in formats:
        joblib_path = outdir / f"{stem}.joblib"
        joblib.dump(est, joblib_path)
        loaded = joblib.load(joblib_path)
        pred = np.asarray(loaded.predict(X), dtype=np.float64)
        close(pred, ref)
        report["formats"]["joblib"] = {
            "path": str(joblib_path),
            "parity": "pass",
            "n": int(X.shape[0]),
            "note": "Export-only; SpinoML refuses joblib/pickle *import* (F-25).",
        }

    report_path = outdir / "parity-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
