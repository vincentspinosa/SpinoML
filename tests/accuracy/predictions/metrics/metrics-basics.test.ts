import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as m from "../../../../src/engine/metrics-api";
import { MetricUndefinedError } from "../../../../src/engine/metrics-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

/** F-16 metric vs hand computation / sklearn defs: abs 1e-10, rel 1e-9. */
function close(a: number, b: number, abs = 1e-10, rel = 1e-9): void {
  const tol = abs + rel * Math.abs(b);
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);
}

describe("Wasm metrics (MET-01 / MET-03 / MET-05)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("MAE / MSE / RMSE on a hand table", () => {
    const y = [1, 2, 3];
    const p = [1, 2, 5];
    close(m.mae(ex, y, p).value, 2 / 3);
    close(m.mse(ex, y, p).value, 4 / 3);
    close(m.rmse(ex, y, p).value, Math.sqrt(4 / 3));
  });

  it("R² perfect fit is 1; constant y is undefined", () => {
    expect(m.r2(ex, [1, 2, 3], [1, 2, 3]).value).toBe(1);
    expect(() => m.r2(ex, [2, 2, 2], [1, 2, 3])).toThrow(MetricUndefinedError);
  });

  it("adjusted R² formula", () => {
    const r = m.r2(ex, [1, 2, 3, 4], [1.1, 1.9, 3.2, 3.8]).value;
    const adj = m.adjustedR2(ex, r, 4, 1);
    close(adj, 1 - (1 - r) * 3 / 2);
  });

  it("MAPE undefined on zero truth; sMAPE on simple pairs", () => {
    expect(() => m.mape(ex, [0, 1], [0.1, 1])).toThrow(MetricUndefinedError);
    close(m.mape(ex, [2, 4], [1, 4]).value, 25);
    close(m.smape(ex, [2, 4], [1, 4]).value, (100 / 2) * (1 / 1.5 + 0));
  });

  it("median AE type-7 and max error", () => {
    close(m.medianAbsoluteError(ex, [1, 2, 3, 4], [2, 2, 2, 2]).value, 1);
    expect(m.maxError(ex, [0, 0, 0], [0, 3, -1]).value).toBe(3);
  });

  it("MSLE and explained variance (sample)", () => {
    close(m.msle(ex, [0, 1], [0, 1]).value, 0);
    const ev = m.explainedVariance(ex, [1, 2, 3], [1, 2, 3]).value;
    expect(ev).toBe(1);
  });

  it("MASE from MAE / scale", () => {
    close(m.maseFromMae(ex, 2, 4), 0.5);
    expect(() => m.maseFromMae(ex, 1, 0)).toThrow(MetricUndefinedError);
  });

  it("binary confusion-derived metrics", () => {
    // y: 1 1 0 0  pred: 1 0 0 1  → TP1 FN1 TN1 FP1
    const y = [1, 1, 0, 0];
    const pred = [1, 0, 0, 1];
    const c = m.binaryConfusion(ex, y, pred);
    expect(c).toEqual({ tn: 1, fp: 1, fn: 1, tp: 1 });
    close(m.accuracy(ex, y, pred), 0.5);
    close(m.precisionFromCounts(ex, c.tp, c.fp), 0.5);
    close(m.recallFromCounts(ex, c.tp, c.fn), 0.5);
    close(m.fBetaFromPR(ex, 0.5, 0.5, 1), 0.5);
    close(m.balancedAccuracyFromCounts(ex, c), 0.5);
    close(m.jaccardFromCounts(ex, c), 1 / 3);
    close(m.mccFromCounts(ex, c), 0);
    close(m.cohenKappaFromCounts(ex, c), 0);
  });

  it("precision undefined when TP+FP=0 (factory MET-10)", () => {
    expect(() => m.precisionFromCounts(ex, 0, 0)).toThrow(MetricUndefinedError);
    expect(m.precisionFromCounts(ex, 0, 0, true)).toBe(0);
  });

  it("log loss and Brier", () => {
    const y = [1, 0];
    const p = [0.9, 0.1];
    const ll = m.logLossBinary(ex, y, p);
    // -0.5*(log(0.9)+log(0.9))
    close(ll, -0.5 * (Math.log(0.9) + Math.log(0.9)));
    close(m.brierScore(ex, y, p), 0.5 * (0.1 * 0.1 + 0.1 * 0.1));
  });

  it("ROC-AUC perfect separator is 1; single class undefined", () => {
    expect(m.rocAucBinary(ex, [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])).toBe(1);
    expect(() => m.rocAucBinary(ex, [1, 1, 1], [0.1, 0.2, 0.3])).toThrow(
      MetricUndefinedError,
    );
  });

  it("average precision for a separable ranking", () => {
    // sklearn AP for y=[0,0,1,1] scores=[0.1,0.4,0.35,0.8]
    // Hand: sorted desc by score: 0.8(1), 0.4(0), 0.35(1), 0.1(0)
    // After 1: P=1 R=0.5 → AP += 0.5*1
    // After 2: P=0.5 R=0.5
    // After 3: P=2/3 R=1 → AP += 0.5*(2/3)
    // After 4: P=0.5 R=1
    // AP = 0.5 + 1/3 = 5/6
    const ap = m.averagePrecisionBinary(ex, [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]);
    close(ap, 5 / 6);
  });

  it("multiclass log loss and confusion", () => {
    const y = [0, 1, 2];
    const probs = [
      0.7, 0.2, 0.1, //
      0.1, 0.8, 0.1, //
      0.2, 0.2, 0.6,
    ];
    const ll = m.logLossMulticlass(ex, y, probs, 3);
    const expected =
      -(Math.log(0.7) + Math.log(0.8) + Math.log(0.6)) / 3;
    close(ll, expected, 1e-9, 1e-8);
    const cm = m.multiclassConfusion(ex, [0, 1, 1], [0, 1, 0], 2);
    expect(cm).toEqual([1, 0, 1, 1]);
  });

  it("excludes missing pairs and reports excluded count", () => {
    const r = m.mae(
      ex,
      [1, 2, 3],
      [1, 9, 3],
      [true, false, true],
      [true, true, true],
    );
    expect(r.excluded).toBe(1);
    expect(r.value).toBe(0);
  });
});
