/** Audit 3 metric corrections vs scikit-learn / its documented formulas. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as m from "../../../../src/engine/metrics-api";
import { calibrationMetrics } from "../../../../src/engine/metrics-calib-api";
import { pcaMetrics } from "../../../../src/engine/metrics-unsup-api";
import { fitPca } from "../../../../src/engine/pca-api";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

describe("metric corrections", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
  });

  it("log loss clips at float64 eps, median AE / MSLE / MCC match sklearn", () => {
    // Probabilities of exactly 0 and 1 exercise the clipping constant.
    const y = [1, 0, 1, 1, 0];
    const p = [1.0, 0.0, 0.0, 0.7, 1e-20];
    const yr = Array.from({ length: 2001 }, (_, i) => Math.sin(i) * 3);
    const pr = yr.map((v, i) => v + Math.cos(i * 1.7));
    const ref = pyRef<{ ll: number; medae: number; msle: number; mcc0: number }>(
      py("predictions/audit-metrics/01.py"),
      { y, p, yr, pr },
    );
    expect(m.logLossBinary(ex, y, p)).toBeCloseTo(ref.ll, 10);
    expect(m.medianAbsoluteError(ex, yr, pr).value).toBeCloseTo(ref.medae, 12);
    expect(m.msle(ex, [0, 1, 2, 3.5], [0.5, 1, 4, 3]).value).toBeCloseTo(ref.msle, 12);
    // Negative target: sklearn raises; so do we (no silent value).
    // log(1 + v) is defined for v > −1, as scikit-learn ≥ 1.5 accepts; v ≤ −1 is refused.
    expect(m.msle(ex, [-0.5, 1], [0, 1]).value).toBeCloseTo(Math.log1p(-0.5) ** 2 / 2, 14);
    expect(() => m.msle(ex, [-1, 1], [0, 1])).toThrow(/≤ −1/);
    // All-positive confusion: denominator 0 → 0 (sklearn), flagged as undefined.
    expect(ref.mcc0).toBe(0);
    const d = m.mccFromCountsDetailed(ex, { tn: 0, fp: 0, fn: 0, tp: 3 });
    expect(d).toEqual({ value: 0, undefinedDenominator: true });
  });

  it("multiclass Brier = mean over samples of Σ_k (p_ik − 1[y_i = k])²", () => {
    const yc = [0, 1, 2, 1, 0];
    const P = [0.7, 0.2, 0.1, 0.1, 0.8, 0.1, 0.2, 0.3, 0.5, 0.3, 0.3, 0.4, 0.5, 0.25, 0.25];
    let expected = 0;
    for (let i = 0; i < yc.length; i++) {
      for (let k = 0; k < 3; k++) expected += (P[i * 3 + k]! - (yc[i] === k ? 1 : 0)) ** 2;
    }
    expected /= yc.length;
    const r = calibrationMetrics(ex, yc, P, 3, { nBins: 2 });
    expect(r.brier).toBeCloseTo(expected, 12);
  });

  it("PCA reconstruction MSE is computed at the fitted model's k", () => {
    const X: number[] = [];
    for (let i = 0; i < 40; i++) X.push(i, 2 * i + Math.sin(i), Math.cos(3 * i));
    const fit1 = fitPca(ex, X, 3, { mode: "integer", k: 1 });
    const ref = pyRef<{ mse: number }>(
      py("predictions/audit-metrics/02.py"),
      { X },
    );
    const withFit = pcaMetrics(ex, X, 3, { mode: "all" }, { fit: fit1 });
    expect(withFit.reconstructionMse).toBeCloseTo(ref.mse, 10);
    expect(ref.mse).toBeGreaterThan(1e-3);
    // The former behaviour (refit with all components) reported ≈ 0.
    expect(pcaMetrics(ex, X, 3).reconstructionMse).toBeLessThan(1e-20);
  });
});
