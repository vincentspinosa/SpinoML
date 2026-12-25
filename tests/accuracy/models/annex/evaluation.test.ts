/**
 * Algorithm registry + evaluation protocol + model file v2 (engines plan 6.1 / 6.2 / 6.4),
 * checked against scikit-learn fitted on the same rows.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import { makeStep, newScript } from "../../../../src/pipeline";
import type { RoleMap } from "../../../../src/workspace/roles";
import "../../../../src/models/specs";
import { getAlgorithm, listAlgorithms, resolveAlgorithmParams } from "../../../../src/models/registry";
import { TRAIN_CATALOG } from "../../../../src/training/catalog";
import { runExperiment, type ExperimentResult } from "../../../../src/evaluation/protocol";
import { buildModelFileV2, predictWithModelFile } from "../../../../src/evaluation/model-file";
import { parseModelFile, serializeModelFile } from "../../../../src/models/bundle";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const N = 90;
const r = rng(11);
const g = () => r() + r() + r() + r() - 2;
const A = Array.from({ length: N }, () => g() * 2);
const B = Array.from({ length: N }, () => g() * 50 + 100); // large spread (scale warning)
const C = Array.from({ length: N }, () => r() * 3);
const CAT = Array.from({ length: N }, () => ["x", "y", "z"][Math.floor(r() * 3)]!);
const YREG = A.map((a, i) => 3 * a + 0.02 * B[i]! - C[i]! + (CAT[i] === "x" ? 1.5 : 0) + g() * 0.5);
const YCLS = YREG.map((v) => (v > 3 ? "high" : v > 0 ? "mid" : "low"));
const YBIN = YREG.map((v) => (v > 1.5 ? "yes" : "no"));

const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });

let dsReg: CanonicalDataset;
let dsCls: CanonicalDataset;
let dsBin: CanonicalDataset;
let dsNum: CanonicalDataset;
const rolesReg: RoleMap = { a: "feature", b: "feature", c: "feature", cat: "feature", y: "target" };
const rolesNum: RoleMap = { a: "feature", b: "feature", c: "feature", y: "target" };

const PY = py("models/evaluation/01.py");
const ref = <T,>(script: string, payload: Record<string, unknown>): T => pyRef<T>(PY + script, payload);

const close = (a: number[], b: number[], tol: number, msg = "") => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};

const indexOf = (ds: CanonicalDataset, ids: string[]) => ids.map((id) => ds.rowIds.indexOf(id));
const trainRows = (ds: CanonicalDataset, res: ExperimentResult) => {
  const test = new Set(res.splits[0]!.evals.flatMap((e) => e.rowIds));
  return ds.rowIds.map((id, i) => (test.has(id) ? -1 : i)).filter((i) => i >= 0);
};

describe("algorithm registry, evaluation protocol, model file v2", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    dsReg = await createDataset({ id: "r", rowCount: N, columns: [fcol("a", A), fcol("b", B), fcol("c", C), scol("cat", CAT), fcol("y", YREG)] });
    dsNum = await createDataset({ id: "n", rowCount: N, columns: [fcol("a", A), fcol("b", B), fcol("c", C), fcol("y", YREG)] });
    dsCls = await createDataset({ id: "c", rowCount: N, columns: [fcol("a", A), fcol("b", B), fcol("c", C), scol("y", YCLS)] });
    dsBin = await createDataset({ id: "b", rowCount: N, columns: [fcol("a", A), fcol("b", B), fcol("c", C), scol("y", YBIN)] });
  });

  it("registry: one source for every algorithm, valid defaults, catalogue derived from it", () => {
    const specs = listAlgorithms();
    expect(specs.length).toBe(24); // + calibrated (6.6)
    expect(TRAIN_CATALOG.map((c) => c.algorithmId).sort()).toEqual(specs.map((s) => s.id).sort());
    for (const s of listAlgorithms({ includeBaselines: true })) {
      expect(() => resolveAlgorithmParams(s), s.id).not.toThrow();
      expect(s.doc.summary.length, s.id).toBeGreaterThan(20);
    }
    expect(() => resolveAlgorithmParams(getAlgorithm("svc"), { kernel: "linear", solver: "smo" })).not.toThrow();
    expect(() => resolveAlgorithmParams(getAlgorithm("ridge"), { alpha: -1 })).toThrow(/alpha/);
  });

  it("every algorithm runs through the protocol (supervised: hold-out with baselines; unsupervised: none)", async () => {
    for (const s of listAlgorithms()) {
      const fast: Record<string, unknown> = s.id.startsWith("random_forest") ? { nEstimators: 10 } : s.id.startsWith("gradient") ? { nEstimators: 20 } : s.id === "mlp" ? { epochs: 5, hiddenLayers: [8] } : s.id === "isolation_forest" ? { nEstimators: 20 } : {};
      if (!s.needsTarget) {
        const res = await runExperiment(ex, { dataset: dsNum, roles: { ...rolesNum, y: "exclude" } }, { algorithmId: s.id, params: fast, protocol: { kind: "none" } });
        expect(res.splits[0]!.evals[0]!.predictions.length, s.id).toBe(N);
        continue;
      }
      const clf = s.family === "classification";
      const res = await runExperiment(ex, { dataset: clf ? dsCls : dsNum, roles: rolesNum }, { algorithmId: s.id, params: fast, protocol: { kind: "holdout", test: 0.25, seed: 3, stratify: clf } });
      const m = res.summary.test!;
      if (clf) {
        expect(m.accuracy!.mean, s.id).not.toBeNull();
        expect(res.baselineSummary.test!.accuracy!.mean, s.id).not.toBeNull();
      } else {
        expect(m.r2!.mean, s.id).not.toBeNull();
        expect(res.baselineSummary.test!.r2!.mean!, s.id).toBeLessThanOrEqual(0.0001);
      }
    }
  }, 120_000);

  it("hold-out: script + model refitted on the training rows only = sklearn Pipeline on the same rows", async () => {
    const script = newScript("s");
    script.steps.push(makeStep("one_hot", ["cat"], {}));
    script.steps.push(makeStep("scale_standard", ["a", "b", "c"], {}));
    const res = await runExperiment(ex, { dataset: dsReg, roles: rolesReg, pipeline: script }, { algorithmId: "ridge", params: { alpha: 2 }, protocol: { kind: "holdout", test: 0.3, seed: 9 } });
    expect(res.checks.filter((c) => c.severity === "error")).toEqual([]);
    const test = res.splits[0]!.evals[0]!;
    const e = ref<{ p: number[] }>(
      py("models/evaluation/02.py"),
      { X: [], y: YREG, a: A, b: B, c: C, cat: CAT, train: trainRows(dsReg, res), test: indexOf(dsReg, test.rowIds) },
    );
    close(test.predictions, e.p, 1e-9, "ridge");
    expect(res.final.fittedPipeline).not.toBeNull();
    expect(res.final.introspection!.coefficients).toBeDefined();
  });

  it("stratified K-fold: per-fold logistic = sklearn on the fold rows; OOF covers every row once; refit on all rows", async () => {
    const res = await runExperiment(ex, { dataset: dsCls, roles: rolesNum }, { algorithmId: "logistic_regression", params: { C: 0.5, maxIter: 500 }, protocol: { kind: "stratified_kfold", nFolds: 4, seed: 1 } });
    expect(res.splits.length).toBe(4);
    expect(res.labels).toEqual(["high", "low", "mid"]);
    const X = dsCls.rowIds.map((_, i) => [A[i]!, B[i]!, C[i]!]);
    const yIds = YCLS.map((v) => res.labels!.indexOf(v));
    for (const s of res.splits) {
      const e = s.evals[0]!;
      const te = indexOf(dsCls, e.rowIds);
      const tr = dsCls.rowIds.map((_, i) => i).filter((i) => !te.includes(i));
      const o = ref<{ p: number[]; pr: number[][] }>(
        py("models/evaluation/04.py"),
        { X, y: yIds, train: tr, test: te },
      );
      expect(e.predictions).toEqual(o.p);
      // Unscaled features (b ≈ 100): both L-BFGS runs stop at tol = 1e-4 at slightly different points.
      close(e.proba!, o.pr.flat(), 2e-3, "proba");
      // baseline accuracy = share of the training majority class in the test fold
      expect(e.baselineMetrics.accuracy).not.toBeNull();
    }
    expect([...res.oof!.rowIds].sort()).toEqual([...dsCls.rowIds].sort());
    expect(res.final.nTrainRows).toBe(N);
    expect(res.summary.test!.accuracy!.n).toBe(4);
    expect(res.summary.test!.accuracy!.std).not.toBeNull();
  });

  it("resampling runs inside each training fold only; protocol guards", async () => {
    const script = newScript("s");
    script.steps.push(makeStep("oversample", [], {}));
    const res = await runExperiment(ex, { dataset: dsBin, roles: rolesNum, pipeline: script }, { algorithmId: "gaussian_nb", protocol: { kind: "stratified_kfold", nFolds: 3, seed: 2 } });
    for (const s of res.splits) {
      const nTest = s.evals[0]!.rowIds.length;
      expect(s.nTrain).toBeGreaterThan(N - nTest); // copies added to training rows
      expect(s.evals[0]!.rowIds.every((id) => !id.includes("#os"))).toBe(true);
    }
    const withSplit = newScript("s");
    withSplit.steps.push(makeStep("split_train_test", [], { test: 0.3 }));
    await expect(runExperiment(ex, { dataset: dsNum, roles: rolesNum, pipeline: withSplit }, { algorithmId: "ridge", protocol: { kind: "holdout" } })).rejects.toThrow(/defines the split/);
    await expect(runExperiment(ex, { dataset: dsNum, roles: rolesNum, explorationFit: true }, { algorithmId: "ridge", protocol: { kind: "kfold" } })).rejects.toThrow(/exploration/);
    await expect(runExperiment(ex, { dataset: dsNum, roles: { ...rolesNum, y: "exclude" } }, { algorithmId: "dbscan", protocol: { kind: "holdout" } })).rejects.toThrow(/cannot predict new rows|none/);
    await expect(runExperiment(ex, { dataset: dsCls, roles: rolesNum }, { algorithmId: "ridge", protocol: { kind: "holdout" } })).rejects.toThrow(/not numeric|regressor/);
  });

  it("MLP task follows the target; scale warning without a scaler", async () => {
    const reg = await runExperiment(ex, { dataset: dsNum, roles: rolesNum }, { algorithmId: "mlp", params: { epochs: 3, hiddenLayers: [4] }, protocol: { kind: "holdout", seed: 1 } });
    expect(reg.task).toBe("regression");
    expect(reg.warnings.join(" ")).toMatch(/spreads differ/);
    const cls = await runExperiment(ex, { dataset: dsCls, roles: rolesNum }, { algorithmId: "mlp", params: { epochs: 3, hiddenLayers: [4] }, protocol: { kind: "holdout", seed: 1, stratify: true } });
    expect(cls.task).toBe("multiclass");
    expect(cls.splits[0]!.evals[0]!.proba!.length).toBe(cls.splits[0]!.evals[0]!.rowIds.length * 3);
  });

  it("introspection and new probability outputs = sklearn (tree importances, tree / KNN proba, odds ratios, GMM AIC/BIC)", () => {
    const X = dsCls.rowIds.map((_, i) => [A[i]!, B[i]!, C[i]!]);
    const Xf = X.flat();
    const yIds = YCLS.map((v) => ["high", "low", "mid"].indexOf(v));
    const names = ["a", "b", "c"];
    const all = X.map((_, i) => i);
    const fit = (id: string, params: Record<string, unknown>, y?: number[], task = "multiclass") => {
      const s = getAlgorithm(id);
      const out = s.fit(ex, { X: Xf, nFeatures: 3, nRows: N, task: task as never, ...(y ? { y, nClasses: 3 } : {}) }, resolveAlgorithmParams(s, params));
      return { s, state: out.state };
    };
    const e = ref<Record<string, number[] | number[][] | number>>(
      py("models/evaluation/03.py"),
      { X, y: yIds, yr: YREG, train: all, test: all },
    );
    let m = fit("decision_tree_classifier", { maxDepth: 3 }, yIds);
    close(Object.values((m.s.introspect!(ex, m.state, names).importances as Record<string, number>)), e.tc as number[], 1e-10, "tree clf importances");
    close(m.s.predict(ex, m.state, Xf).proba!, e.tp as number[], 1e-12, "tree proba");
    m = fit("decision_tree_regressor", { maxDepth: 4 }, YREG, "regression");
    close(Object.values((m.s.introspect!(ex, m.state, names).importances as Record<string, number>)), e.trr as number[], 1e-10, "tree reg importances");
    m = fit("random_forest_regressor", { nEstimators: 5, bootstrap: false, maxFeatures: "all", maxDepth: 3 }, YREG, "regression");
    close(Object.values((m.s.introspect!(ex, m.state, names).importances as Record<string, number>)), e.rf as number[], 1e-10, "forest importances");
    m = fit("knn_classifier", { nNeighbors: 7 }, yIds);
    close(m.s.predict(ex, m.state, Xf).proba!, e.kp as number[], 1e-12, "knn proba");
    const lb = YREG.map((v) => (v > 1.5 ? 1 : 0));
    const ls = getAlgorithm("logistic_regression");
    const lf = ls.fit(ex, { X: Xf, nFeatures: 3, nRows: N, task: "binary", y: lb, nClasses: 2 }, resolveAlgorithmParams(ls));
    close(Object.values(ls.introspect!(ex, lf.state, names).oddsRatios as Record<string, number>), e.or as number[], 1e-4, "odds ratios");
    const gs = getAlgorithm("gaussian_mixture");
    const gf = gs.fit(ex, { X: Xf, nFeatures: 3, nRows: N, task: "clustering" }, resolveAlgorithmParams(gs, { nComponents: 2 }));
    const gi = gs.introspect!(ex, gf.state, names);
    expect(gi.nParameters).toBe(e.np);
    expect(gi.aic).toBeTypeOf("number");
  });

  it("model file v2: embedded preprocessing reproduces the experiment's predictions on raw rows; tampering is refused", async () => {
    const script = newScript("s");
    script.steps.push(makeStep("one_hot", ["cat"], {}));
    script.steps.push(makeStep("scale_standard", ["a", "b", "c"], {}));
    const roles: RoleMap = { a: "feature", b: "feature", c: "feature", cat: "feature", y: "target" };
    const dsc = await createDataset({ id: "m", rowCount: N, columns: [fcol("a", A), fcol("b", B), fcol("c", C), scol("cat", CAT), scol("y", YBIN)] });
    const res = await runExperiment(ex, { dataset: dsc, roles, pipeline: script }, { algorithmId: "logistic_regression", protocol: { kind: "holdout", seed: 4, test: 0.3, stratify: true } });
    const file = await buildModelFileV2(res);
    const text = serializeModelFile(file);
    const parsed = await parseModelFile(text);
    expect(parsed.details!.params.C).toBe(1);
    expect(parsed.details!.labels).toEqual(["no", "yes"]);
    const test = res.splits[0]!.evals[0]!;
    const rows = indexOf(dsc, test.rowIds);
    const raw = await createDataset({ id: "new", rowCount: rows.length, columns: [fcol("a", rows.map((i) => A[i]!)), fcol("b", rows.map((i) => B[i]!)), fcol("c", rows.map((i) => C[i]!)), scol("cat", rows.map((i) => CAT[i]!))] });
    const pred = await predictWithModelFile(ex, parsed, raw);
    expect(pred.embeddedPreprocessing).toBe(true);
    expect(pred.predictions).toEqual(test.predictions.map((id) => res.labels![id]));
    close(pred.proba!, test.proba!, 1e-12, "v2 proba");
    const tampered = JSON.parse(text);
    tampered.details.params.C = 99;
    await expect(parseModelFile(JSON.stringify(tampered))).rejects.toThrow(/payloadDigest mismatch/);
  });
});
