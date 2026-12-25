import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  FACTORY_OUTLIER,
  fitOutlierZ,
  fitOutlierModZ,
  fitOutlierIqr,
  fitOutlierPercentile,
  detectOutliers,
  applyOutlierAction,
  fitDetectApplyOutliers,
} from "../../../../src/engine/outliers-api";
import {
  fitDetectIForestOutliers,
  IFOREST_PREPROCESS_EXPLORATION_WARNING,
} from "../../../../src/preprocessing/outliers/iforest";
import {
  varianceThreshold,
  correlationFilter,
  fRegressionScores,
  fClassifScores,
  mutualInfoDiscrete,
  mutualInfoClassifScores,
  selectKBest,
  selectPercentile,
  rfeLinear,
  modelBasedLinear,
  FACTORY_FEATURE_SELECT,
} from "../../../../src/engine/feature-select-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("P-26 outliers", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("Z-score: factory 3, sample std; far point flagged; missing never flagged", () => {
    // N=12 zeros + one spike: z_spike = 11/√12 ≈ 3.18 > 3
    const values = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 100];
    const valid = values.map(() => true);
    const state = fitOutlierZ(ex, values, valid);
    expect(state.threshold).toBe(FACTORY_OUTLIER.zThreshold);
    expect(state.mean).toBeCloseTo(100 / 13, 10);
    const flags = detectOutliers(ex, values, valid, state);
    expect(flags[12]).toBe(true);
    expect(flags.slice(0, 12).every((f) => !f)).toBe(true);

    const withMiss = [...values];
    const missValid = [...valid];
    missValid[12] = false;
    const flagsMiss = detectOutliers(ex, withMiss, missValid, state);
    expect(flagsMiss[12]).toBe(false);
  });

  it("modified Z uses median/MAD × 1.4826; factory threshold 3.5", () => {
    const values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100];
    const valid = values.map(() => true);
    const state = fitOutlierModZ(ex, values, valid);
    expect(state.threshold).toBe(FACTORY_OUTLIER.modZThreshold);
    expect(state.median).toBe(5.5);
    const flags = detectOutliers(ex, values, valid, state);
    expect(flags[9]).toBe(true);
  });

  it("IQR factory 1.5 and percentile 1–99 type-7; cap equals winsorize", () => {
    const values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100];
    const valid = values.map(() => true);
    const iqr = fitOutlierIqr(ex, values, valid);
    expect(iqr.iqrMult).toBe(1.5);
    const flags = detectOutliers(ex, values, valid, iqr);
    expect(flags[9]).toBe(true);

    const capped = applyOutlierAction(ex, values, valid, flags, "cap", iqr);
    const wins = applyOutlierAction(ex, values, valid, flags, "winsorize", iqr);
    expect(capped.values).toEqual(wins.values);
    expect(capped.values[9]).toBeCloseTo(iqr.hi, 12);

    const pct = fitOutlierPercentile(ex, values, valid);
    expect(pct.pLo).toBe(0.01);
    expect(pct.pHi).toBe(0.99);
    const pf = detectOutliers(ex, values, valid, pct);
    expect(pf[9]).toBe(true);
  });

  it("replace / remove / flag actions; train-only fit ignores held-out spike", () => {
    const values = [1, 2, 3, 4, 5, 100];
    const valid = values.map(() => true);
    // Fit on first 5 only — 100 never enters mean/std
    const { state, flags, values: out, valid: outV } = fitDetectApplyOutliers(
      ex,
      values,
      valid,
      "z",
      "replace",
      { fitRowIndices: [0, 1, 2, 3, 4], replaceConst: -1 },
    );
    expect(state.mean).toBeCloseTo(3, 12);
    expect(flags[5]).toBe(true);
    expect(out[5]).toBe(-1);

    const miss = fitDetectApplyOutliers(ex, values, valid, "z", "set_missing", {
      fitRowIndices: [0, 1, 2, 3, 4],
    });
    expect(miss.valid[5]).toBe(false);
    expect(miss.keepRows.every(Boolean)).toBe(true);

    // "remove" drops rows: values untouched, row mask returned to the operation.
    const rem = fitDetectApplyOutliers(ex, values, valid, "z", "remove", {
      fitRowIndices: [0, 1, 2, 3, 4],
    });
    expect(rem.values).toEqual(values);
    expect(rem.keepRows).toEqual([true, true, true, true, true, false]);

    const fl = fitDetectApplyOutliers(ex, values, valid, "z", "flag", {
      fitRowIndices: [0, 1, 2, 3, 4],
    });
    expect(fl.values[5]).toBe(100);
    expect(fl.flags[5]).toBe(true);
    expect(fl.indicator).toEqual([0, 0, 0, 0, 0, 1]);
  });
});

describe("P-27 Isolation Forest preprocess", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("reuses model IF; exploration warns; predictive requires train indices", () => {
    // 20 inliers near origin + 2 far outliers
    const rows: number[] = [];
    for (let i = 0; i < 20; i++) {
      rows.push(i * 0.01, i * 0.01);
    }
    rows.push(50, 50, -50, -50);
    const explor = fitDetectIForestOutliers(ex, rows, 2, {
      mode: "exploration",
      nEstimators: 50,
      seed: 0n,
    });
    expect(explor.fit.explorationWarning).toBe(
      IFOREST_PREPROCESS_EXPLORATION_WARNING,
    );
    expect(explor.outlierFlags.length).toBe(22);

    expect(() =>
      fitDetectIForestOutliers(ex, rows, 2, { mode: "predictive" }),
    ).toThrow(/fitRowIndices/);

    const trainIdx = Array.from({ length: 20 }, (_, i) => i);
    const pred = fitDetectIForestOutliers(ex, rows, 2, {
      mode: "predictive",
      fitRowIndices: trainIdx,
      nEstimators: 50,
      seed: 0n,
    });
    expect(pred.fit.explorationWarning).toBeUndefined();
    // Far points should score more abnormal (lower score_samples / higher anomaly)
    const inlierScore =
      (pred.scores[0]! + pred.scores[1]! + pred.scores[2]!) / 3;
    const outlierScore = (pred.scores[20]! + pred.scores[21]!) / 2;
    expect(inlierScore).toBeGreaterThan(outlierScore);
  });
});

describe("P-30 feature selection", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("variance threshold factory 0 drops constants", () => {
    // col0 constant, col1 varies
    const X = [1, 0, 1, 1, 1, 2, 1, 3];
    const valid = X.map(() => true);
    const { keep, variances } = varianceThreshold(ex, X, valid, 4, 2, 0);
    expect(variances[0]).toBe(0);
    expect(variances[1]!).toBeGreaterThan(0);
    expect(keep).toEqual([false, true]);
  });

  it("correlation filter drops later column at |r|≥0.95", () => {
    // col0 = col1 (perfect), col2 independent
    const X = [1, 1, 0, 2, 2, 1, 3, 3, 0, 4, 4, 1];
    const valid = X.map(() => true);
    const keep = correlationFilter(
      ex,
      X,
      valid,
      4,
      3,
      FACTORY_FEATURE_SELECT.corrThreshold,
    );
    expect(keep[0]).toBe(true);
    expect(keep[1]).toBe(false); // later of the pair
    expect(keep[2]).toBe(true);
  });

  it("F-regression: informative feature scores higher", () => {
    const n = 20;
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < n; i++) {
      const t = i / n;
      X.push(t, Math.sin(i)); // col0 ≈ y, col1 noise-ish
      y.push(t);
    }
    const validX = X.map(() => true);
    const validY = y.map(() => true);
    const scores = fRegressionScores(ex, X, validX, y, validY, n, 2);
    expect(scores[0]!).toBeGreaterThan(scores[1]!);
    expect(scores[0]!).toBeGreaterThan(100);
  });

  it("ANOVA F: class-separating feature scores higher", () => {
    const X = [
      0, 10, 0.1, 10.1, 0.2, 9.9, // class 0 low on col0, high col1
      10, 0, 10.1, 0.1, 9.9, 0.2, // class 1 high col0, low col1
    ];
    const y = [0, 0, 0, 1, 1, 1];
    const validX = X.map(() => true);
    const validY = y.map(() => true);
    const scores = fClassifScores(ex, X, validX, y, validY, 6, 2, 2);
    expect(scores[0]!).toBeGreaterThan(1);
    expect(scores[1]!).toBeGreaterThan(1);
  });

  it("discrete MI: perfect dependence > independence", () => {
    const x = [0, 0, 1, 1, 0, 1];
    const y = [0, 0, 1, 1, 0, 1];
    const yInd = [0, 1, 0, 1, 0, 1];
    const v = x.map(() => true);
    const miDep = mutualInfoDiscrete(ex, x, v, y, v, 2, 2);
    const miInd = mutualInfoDiscrete(ex, x, v, yInd, v, 2, 2);
    expect(miDep).toBeGreaterThan(miInd);
    expect(miDep).toBeGreaterThan(0.5);
  });

  it("binned MI classif + SelectKBest / SelectPercentile", () => {
    const n = 30;
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < n; i++) {
      const cls = i < n / 2 ? 0 : 1;
      X.push(cls + 0.01 * i, ((i * 17) % 10) / 10); // col0 tied to class
      y.push(cls);
    }
    const validX = X.map(() => true);
    const validY = y.map(() => true);
    const scores = mutualInfoClassifScores(ex, X, validX, y, validY, n, 2, 2);
    expect(scores[0]!).toBeGreaterThan(scores[1]!);

    const kKeep = selectKBest(ex, scores, 1);
    expect(kKeep).toEqual([true, false]);
    const pKeep = selectPercentile(ex, [10, 1, 5], 50);
    // ceil(0.5*3)=2 → top two scores 10 and 5
    expect(pKeep).toEqual([true, false, true]);
  });

  it("RFE with OLS drops weakest |coef|; model-based median threshold", () => {
    const n = 40;
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < n; i++) {
      const a = i / n;
      const b = Math.sin(i);
      const noise = ((i * 17) % 10) / 100;
      X.push(a, b, noise);
      y.push(2 * a + 0.01 * b);
    }
    const rfe = rfeLinear(ex, X, y, n, 3, { nFeaturesToSelect: 1, step: 1 });
    expect(rfe.keep.filter(Boolean).length).toBe(1);
    expect(rfe.keep[0]).toBe(true); // dominant feature

    const mb = modelBasedLinear(ex, X, y, n, 3, { threshold: "median" });
    expect(mb.keep.length).toBe(3);
    expect(Math.abs(mb.coef[0]!)).toBeGreaterThan(Math.abs(mb.coef[2]!));
  });
});
