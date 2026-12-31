/** Folds, permutation importance and probability calibration vs scikit-learn on the same data. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { ColumnData } from "../../../../src/dataset/types";
import { makeStep, newScript } from "../../../../src/pipeline";
import "../../../../src/models/specs";
import { getAlgorithm, resolveAlgorithmParams } from "../../../../src/models/registry";
import { fitSubset, matrixFolds, permutationIndices, permutationImportance, predictGlobal, type MatrixData } from "../../../../src/models/selection";
import { isotonicFit, isotonicPredict } from "../../../../src/engine/calibration-api";
import { runExperiment } from "../../../../src/evaluation/protocol";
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
const r = rng(5);
const g = () => r() + r() + r() + r() - 2;
const N = 80;
const P = 6;
const X = Array.from({ length: N }, () => Array.from({ length: P }, () => g() * 2));
const Xf = X.flat();
const YR = X.map((x) => 3 * x[0]! - 2 * x[2]! + 0.7 * x[4]! + g() * 0.8);
const YB = X.map((x) => (x[0]! - x[2]! + 0.8 * g() > 0 ? 1 : 0));
const YM = X.map((x) => (x[0]! + 0.5 * g() > 0.6 ? 2 : x[2]! + 0.5 * g() > 0 ? 1 : 0));
const reg: MatrixData = { X: Xf, nFeatures: P, y: YR, task: "regression" };

const HEAD = py("preprocessing/selection-calibration/01.py");
const ref = <T,>(s: string, extra: Record<string, unknown> = {}): T => pyRef<T>(HEAD + s, { X, yr: YR, yb: YB, ym: YM, ...extra });
const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("folds, permutation importance, calibration", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });
  const lin = () => getAlgorithm("linear_regression");
  const pLin = () => resolveAlgorithmParams(lin());

  it("folds = sklearn KFold / StratifiedKFold (shuffle=False)", () => {
    const e = ref<{ k: number[][]; s: number[][] }>(py("preprocessing/selection-calibration/02.py"));
    expect(matrixFolds(ex, YR, "regression", 5).map((f) => f.test)).toEqual(e.k);
    expect(matrixFolds(ex, YM, "multiclass", 5).map((f) => f.test)).toEqual(e.s);
  });

  it("permutation importance = sklearn's formula on the same permutations", () => {
    const m = fitSubset(ex, lin(), pLin(), reg, null, [0, 1, 2, 3, 4, 5]);
    const res = permutationImportance(ex, (Xp) => predictGlobal(ex, lin(), m, Xp, 0), reg, { nRepeats: 4, seed: 9n });
    const perms = permutationIndices(ex, N, P, 4, 9n);
    const e = ref<{ base: number; imp: number[][] }>(py("preprocessing/selection-calibration/04.py"), { perms });
    expect(Math.abs(res.baseline - e.base)).toBeLessThan(1e-12);
    res.importances.forEach((row, j) => near(row, e.imp[j]!, 1e-11, `perm ${j}`));
    const npStd = pyRef<number[]>(py("preprocessing/selection-calibration/05.py"), res.importances);
    near(res.std, npStd, 1e-12, "std");
    expect(res.mean[0]!).toBeGreaterThan(res.mean[1]!);
  });

  it("isotonic regression = sklearn IsotonicRegression (ties, weights, clipping)", () => {
    const rr = rng(3);
    const x = Array.from({ length: 50 }, () => Math.round(rr() * 20) / 4);
    const y = x.map((v) => (rr() < 0.15 + 0.035 * v ? 1 : 0) + 0.1 * rr());
    const w = x.map(() => 0.5 + rr());
    const grid = [-1, 0, 0.3, 1.1, 2.6, 3.333, 4.9, 5, 7];
    const e = pyRef<{ tx: number[]; ty: number[]; p: number[]; tx2: number[]; p2: number[] }>(py("preprocessing/selection-calibration/06.py"), { x, y, w, g: grid });
    const f = isotonicFit(ex, x, y, w);
    expect(f.x).toEqual(e.tx);
    near(f.y, e.ty, 1e-14, "thresholds y");
    near(isotonicPredict(ex, f, grid), e.p, 1e-14, "predict");
    const f2 = isotonicFit(ex, x, y);
    expect(f2.x).toEqual(e.tx2);
    near(isotonicPredict(ex, f2, grid), e.p2, 1e-14, "predict unweighted");
  });

  it("CalibratedClassifierCV: sigmoid / isotonic, ensemble on / off, decision or proba", () => {
    const cases = [
      { base: "logistic_regression", bp: { tol: 1e-10, maxIter: 2000 }, py: "LogisticRegression(tol=1e-10, max_iter=2000)", method: "sigmoid", ensemble: true, y: "yb" },
      { base: "logistic_regression", bp: { tol: 1e-10, maxIter: 2000 }, py: "LogisticRegression(tol=1e-10, max_iter=2000)", method: "isotonic", ensemble: true, y: "ym" },
      { base: "logistic_regression", bp: { tol: 1e-10, maxIter: 2000 }, py: "LogisticRegression(tol=1e-10, max_iter=2000)", method: "sigmoid", ensemble: false, y: "ym" },
      { base: "logistic_regression", bp: { C: 0.1, tol: 1e-10, maxIter: 2000 }, py: "LogisticRegression(C=0.1, tol=1e-10, max_iter=2000)", method: "isotonic", ensemble: false, y: "yb" },
      { base: "logistic_regression", bp: { C: 0.1, tol: 1e-10, maxIter: 2000 }, py: "LogisticRegression(C=0.1, tol=1e-10, max_iter=2000)", method: "sigmoid", ensemble: true, y: "ym" },
    ] as const;
    const e = ref<number[][]>(py("preprocessing/selection-calibration/07.py"), { cases });
    const spec = getAlgorithm("calibrated");
    cases.forEach((c, i) => {
      const y = c.y === "yb" ? YB : YM;
      const k = c.y === "yb" ? 2 : 3;
      const params = resolveAlgorithmParams(spec, { baseAlgorithm: c.base, baseParams: JSON.stringify(c.bp), method: c.method, ensemble: c.ensemble } as never);
      const fit = spec.fit(ex, { X: Xf, nFeatures: P, nRows: N, y, task: k === 2 ? "binary" : "multiclass", nClasses: k }, params);
      const out = spec.predict(ex, fit.state as never, Xf);
      near(out.proba!, e[i]!, c.method === "sigmoid" ? 2e-6 : 1e-6, `${c.base} ${c.method} ensemble=${c.ensemble}`);
      expect(out.predictions.length).toBe(N);
    });
  });

  it("pipeline step inside the evaluation protocol, permutation importance per fold", async () => {
    const col = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
    const ds = await createDataset({ id: "s", rowCount: N, columns: [...Array.from({ length: P }, (_, j) => col(`x${j}`, X.map((x) => x[j]!))), col("y", YR)] });
    const roles = Object.fromEntries([...Array.from({ length: P }, (_, j) => [`x${j}`, "feature"]), ["y", "target"]]);
    const script = newScript("sel");
    script.steps.push(makeStep("keep_columns", ["x0", "x2", "x4", "y"], {}));
    const res = await runExperiment(ex, { dataset: ds, roles, pipeline: script }, { algorithmId: "linear_regression", protocol: { kind: "kfold", nFolds: 4, shuffle: false }, permutationImportance: { nRepeats: 3 } });
    expect(res.featureNames).toEqual(["x0", "x2", "x4"]);
    expect(res.permutationImportance!.perSplit.length).toBe(4);
    expect(res.permutationImportance!.mean.length).toBe(3);
    expect(res.permutationImportance!.mean[0]!).toBeGreaterThan(res.permutationImportance!.mean[2]!);
  });
});
