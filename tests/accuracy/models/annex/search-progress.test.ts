/**
 * Search v2 + nested cross-validation (engines plan 6.7) vs scikit-learn GridSearchCV, and
 * progress / cancellation (6.8): chunked forest, boosting and MLP fits are identical to one call.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import type { RoleMap } from "../../../../src/workspace/roles";
import { fitRandomForest } from "../../../../src/engine/cart-api";
import { fitGbmClassifier, fitGbmRegressor, predictGbmClassifier, predictGbmRegressor } from "../../../../src/engine/gbm-api";
import { fitMlp, type MlpFitOptions } from "../../../../src/engine/mlp-api";
import { CancelledError } from "../../../../src/core/progress";
import { planExperimentSplits, runExperiment } from "../../../../src/evaluation/protocol";
import { getAlgorithm } from "../../../../src/models/registry";
import { gridCandidates, randomCandidates, runNestedSearch, runSearch, suggestDimension, searchableParams } from "../../../../src/search/experiment-search";
import { pyRef, py } from "../../py-ref";
import { recordNear } from "../../validation-record";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const r = rng(17);
const g = () => r() + r() + r() + r() - 2;
const N = 72;
const X = Array.from({ length: N }, () => [g() * 2, g(), r() * 3, g()]);
const YR = X.map((x) => 2 * x[0]! - x[1]! + 0.3 * x[2]! * x[2]! + g() * 0.7);
const YC = YR.map((v) => (v > 1 ? "b" : "a"));
const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const roles: RoleMap = { x0: "feature", x1: "feature", x2: "feature", x3: "feature", y: "target" };
const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("search v2, nested CV, progress and cancel", () => {
  let ex: EngineExports;
  let dsR: CanonicalDataset;
  let dsC: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    const cols = [0, 1, 2, 3].map((j) => fcol(`x${j}`, X.map((x) => x[j]!)));
    dsR = await createDataset({ id: "r", rowCount: N, columns: [...cols, fcol("y", YR)] });
    dsC = await createDataset({ id: "c", rowCount: N, columns: [...cols, scol("y", YC)] });
  });

  it("spaces from the schema; grid = sklearn ParameterGrid order; random draws reproducible", () => {
    const ridge = getAlgorithm("ridge");
    expect(searchableParams(ridge).map((p) => p.name)).toContain("alpha");
    expect(suggestDimension(ridge.params.find((p) => p.name === "alpha")!)).toEqual({ kind: "log_uniform", low: 0.1, high: 10 });
    const space = { b: { kind: "list" as const, values: [1, 2] }, a: { kind: "list" as const, values: ["x", "y", "z"] } };
    const e = pyRef<Record<string, unknown>[]>(py("models/search-progress/01.py"));
    expect(gridCandidates(space)).toEqual(e);
    const rs = { alpha: { kind: "log_uniform" as const, low: 1e-3, high: 10 }, fitIntercept: { kind: "list" as const, values: [true, false] } };
    const c1 = randomCandidates(ex, rs, 8, 4n);
    expect(randomCandidates(ex, rs, 8, 4n)).toEqual(c1);
    for (const c of c1) expect(c.alpha as number).toBeGreaterThanOrEqual(1e-3);
    expect(randomCandidates(ex, space, 4, 1n).length).toBe(4);
    expect(new Set(randomCandidates(ex, space, 4, 1n).map((c) => JSON.stringify(c))).size).toBe(4); // without replacement
  });

  it("grid search = sklearn GridSearchCV (same folds): every candidate's mean / std score, best index", async () => {
    const space = { alpha: { kind: "list" as const, values: [0.01, 1, 30, 300] }, fitIntercept: { kind: "list" as const, values: [true, false] } };
    const out = await runSearch(ex, { dataset: dsR, roles }, { algorithmId: "ridge", protocol: { kind: "kfold", nFolds: 5, shuffle: false }, search: { strategy: "grid", space } });
    const folds = planExperimentSplits(ex, { dataset: dsR, roles }, { algorithmId: "ridge", protocol: { kind: "kfold", nFolds: 5, shuffle: false } });
    const e = pyRef<{ mean: number[]; std: number[]; best: number }>(py("models/search-progress/02.py"), { X, y: YR, folds });
    near(out.trials.map((t) => t.score!), e.mean, 1e-10, "mean r2");
    near(out.trials.map((t) => t.std!), e.std, 1e-9, "std (sample)");
    expect(out.bestIndex).toBe(e.best);
    expect(out.best!.params.alpha).toBe(out.bestParams!.alpha);
    expect(out.preset!.algorithmId).toBe("ridge");
  });

  it("nested CV = sklearn cross_validate(GridSearchCV) on the same outer / inner folds", async () => {
    const space = { C: { kind: "list" as const, values: [0.01, 0.3, 10] } };
    const outerP = { kind: "kfold" as const, nFolds: 3, shuffle: false };
    const res = await runNestedSearch(ex, { dataset: dsC, roles }, { algorithmId: "logistic_regression", params: { tol: 1e-10, maxIter: 2000 }, protocol: { kind: "kfold", nFolds: 4, shuffle: false }, outer: outerP, search: { strategy: "grid", space }, finalSearch: true });
    const outer = planExperimentSplits(ex, { dataset: dsC, roles }, { algorithmId: "logistic_regression", protocol: outerP });
    const e = pyRef<{ acc: number[]; best: number[] }>(py("models/search-progress/03.py"), { X, y: YC, outer });
    expect(res.folds.map((f) => f.bestParams!.C)).toEqual(e.best);
    near(res.folds.map((f) => f.outerMetrics.accuracy!), e.acc, 1e-12, "outer accuracy");
    expect(res.summary.accuracy!.n).toBe(3);
    expect(res.final!.bestParams).not.toBeNull();
  });

  it("chunked fits (progress) = one call: random forest, boosting, MLP (early stopping, plateau, one-cycle)", () => {
    const Xf = X.flat();
    const yc = YC.map((v) => (v === "b" ? 1 : 0));
    const seen: number[] = [];
    const prog = { onProgress: (d: number, t: number) => seen.push(d / t) };
    for (const task of ["regressor", "classifier"] as const) {
      const o = { task, nEstimators: 23, oobScore: true, seed: 5n, ...(task === "classifier" ? { nClasses: 2 } : {}) } as Parameters<typeof fitRandomForest>[4];
      const y = task === "classifier" ? yc : YR;
      const a = fitRandomForest(ex, Xf, y, 4, o);
      const b = fitRandomForest(ex, Xf, y, 4, { ...o, progress: prog });
      expect(b).toEqual(a);
    }
    expect(seen.at(-1)).toBe(1);
    expect(seen.length).toBeGreaterThan(5);
    const gr = { nEstimators: 37, maxDepth: 3, subsample: 0.8, seed: 2n };
    const ga = fitGbmRegressor(ex, Xf, YR, 4, gr);
    const gb = fitGbmRegressor(ex, Xf, YR, 4, { ...gr, progress: prog });
    expect(predictGbmRegressor(ex, Xf, gb)).toEqual(predictGbmRegressor(ex, Xf, ga));
    expect(gb.importances).toEqual(ga.importances);
    const ca = fitGbmClassifier(ex, Xf, yc, 4, 2, gr);
    const cb = fitGbmClassifier(ex, Xf, yc, 4, 2, { ...gr, progress: prog });
    expect(predictGbmClassifier(ex, Xf, cb).proba).toEqual(predictGbmClassifier(ex, Xf, ca).proba);
    const es = fitGbmRegressor(ex, Xf, YR, 4, { ...gr, nEstimators: 200, nIterNoChange: 3, validationFraction: 0.2 });
    expect(fitGbmRegressor(ex, Xf, YR, 4, { ...gr, nEstimators: 200, nIterNoChange: 3, validationFraction: 0.2, progress: prog }).nEstimatorsFitted).toBe(es.nEstimatorsFitted);
    const mlps: MlpFitOptions[] = [
      { hiddenLayers: [6], epochs: 47, batchSize: 8, seed: 3n, dropout: 0.1 },
      { hiddenLayers: [6], epochs: 80, batchSize: 8, seed: 3n, earlyStopping: true, patience: 4, validationFraction: 0.2, learningRate: 0.05 },
      { hiddenLayers: [6, 4], epochs: 40, batchSize: 16, seed: 3n, lrSchedule: "plateau", schedulePlateauPatience: 1, batchNorm: true },
      { hiddenLayers: [6], epochs: 33, batchSize: 8, seed: 3n, lrSchedule: "one_cycle", optimizer: "nadam", learningRate: 0.02 },
    ];
    for (const o of mlps) {
      const a = fitMlp(ex, Xf, YR, 4, "regression", o);
      const b = fitMlp(ex, Xf, YR, 4, "regression", { ...o, progress: prog });
      expect(b.params, `${o.lrSchedule ?? ""} ${o.earlyStopping ?? ""}`).toEqual(a.params);
      expect(b.history).toEqual(a.history);
      expect(b.earlyStoppedEpoch).toBe(a.earlyStoppedEpoch);
      expect(b.bnRunning).toEqual(a.bnRunning);
    }
  });

  it("cancel: fits, experiments and searches stop with CancelledError; the next fit is unaffected", async () => {
    const Xf = X.flat();
    let calls = 0;
    const stop = { isCancelled: () => ++calls > 2 };
    expect(() => fitRandomForest(ex, Xf, YR, 4, { task: "regressor", nEstimators: 40, seed: 1n, progress: stop })).toThrow(CancelledError);
    calls = 0;
    expect(() => fitMlp(ex, Xf, YR, 4, "regression", { hiddenLayers: [4], epochs: 40, seed: 1n, progress: stop })).toThrow(CancelledError);
    calls = 0;
    expect(() => fitGbmRegressor(ex, Xf, YR, 4, { nEstimators: 40, progress: stop })).toThrow(CancelledError);
    // state was reset: a plain fit equals a fresh one
    expect(fitRandomForest(ex, Xf, YR, 4, { task: "regressor", nEstimators: 9, seed: 1n })).toEqual(fitRandomForest(ex, Xf, YR, 4, { task: "regressor", nEstimators: 9, seed: 1n }));
    const stages: string[] = [];
    let n = 0;
    await expect(
      runExperiment(ex, { dataset: dsR, roles }, { algorithmId: "random_forest_regressor", params: { nEstimators: 30 }, protocol: { kind: "kfold", nFolds: 3 } }, { onProgress: (p) => stages.push(p.stage), isCancelled: () => ++n > 6 }),
    ).rejects.toBeInstanceOf(CancelledError);
    expect(stages).toContain("model");
    let m = 0;
    await expect(runSearch(ex, { dataset: dsR, roles }, { algorithmId: "ridge", protocol: { kind: "kfold", nFolds: 3 }, search: { strategy: "grid", space: { alpha: { kind: "list", values: [1, 2, 3] } } } }, { isCancelled: () => ++m > 2 })).rejects.toBeInstanceOf(CancelledError);
  });
});
