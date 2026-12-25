/** Tree / forest / boosting options (engines plan 6.3) vs scikit-learn. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitDecisionTree, fitRandomForest, predictDecisionTree, predictRandomForest } from "../../../../src/engine/cart-api";
import { fitGbmClassifier, fitGbmRegressor, predictGbmClassifier, predictGbmRegressor } from "../../../../src/engine/gbm-api";
import { treeImportances } from "../../../../src/engine/introspect-api";
import { exportTreeRules, pruningPath } from "../../../../src/engine/tree-tools";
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
const N = 90;
const P = 3;
const r = rng(41);
const g = () => r() + r() + r() + r() - 2;
const X = Array.from({ length: N }, () => [g() * 2, r() * 10, g()]);
const YR = X.map((x) => Math.sin(x[0]!) * 3 + 0.3 * x[1]! + x[2]! * x[2]! + g() * 0.4);
const YB: number[] = YR.map((v) => (v > 2 ? 1 : 0));
const YM = YR.map((v) => (v > 3 ? 2 : v > 1 ? 1 : 0));
const W = X.map(() => 0.3 + 2 * r());
const Xf = X.flat();

const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};
const HEAD = py("models/trees-ext/01.py");
const ref = <T,>(s: string): T => pyRef<T>(HEAD + s, { X, yr: YR, yb: YB, ym: YM, w: W });

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("tree, forest and boosting options", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  it("max_leaf_nodes (best-first) and min_weight_fraction_leaf = sklearn predictions; weighted importances", () => {
    const e = ref<Record<string, number[] | number>>(py("models/trees-ext/02.py"));
    const r7 = fitDecisionTree(ex, Xf, YR, P, { task: "regressor", maxLeafNodes: 7 });
    near(predictDecisionTree(ex, Xf, r7), e.r7 as number[], 1e-12, "max_leaf_nodes reg");
    expect(exportTreeRules(r7, ["a", "b", "c"]).rules.length).toBe(e.r7n);
    const c5 = fitDecisionTree(ex, Xf, YM, P, { task: "classifier", nClasses: 3, maxLeafNodes: 5 });
    near(predictRandomForest(ex, Xf, { ...c5, treeRoots: [c5.root], nEstimators: 1 } as never).proba!, e.c5 as number[], 1e-12, "max_leaf_nodes clf");
    const mw = fitDecisionTree(ex, Xf, YR, P, { task: "regressor", minWeightFractionLeaf: 0.1, sampleWeights: W });
    near(predictDecisionTree(ex, Xf, mw), e.mw as number[], 1e-12, "min_weight_fraction_leaf");
    // min_samples_leaf 5: tiny nodes split perfectly by two features are ties that sklearn breaks at random.
    const cb = fitDecisionTree(ex, Xf, YM, P, { task: "classifier", nClasses: 3, classWeight: "balanced", maxDepth: 3, minSamplesLeaf: 10 });
    near(treeImportances(ex, cb, [cb.root])!, e.imp as number[], 1e-10, "balanced importances");
    const rw = fitDecisionTree(ex, Xf, YR, P, { task: "regressor", maxDepth: 4, minSamplesLeaf: 5, sampleWeights: W });
    near(treeImportances(ex, rw, [rw.root])!, e.impw as number[], 1e-10, "weighted importances");
  });

  it("cost-complexity pruning path = sklearn; rules partition the rows and reproduce predictions", () => {
    const e = ref<Record<string, number[]>>(py("models/trees-ext/03.py"));
    const rt = fitDecisionTree(ex, Xf, YR, P, { task: "regressor", maxDepth: 5 });
    const pr = pruningPath(ex, rt);
    near(pr.ccpAlphas, e.ra!, 1e-9, "reg alphas");
    near(pr.impurities, e.ri!, 1e-9, "reg impurities");
    const ct = fitDecisionTree(ex, Xf, YM, P, { task: "classifier", nClasses: 3, maxDepth: 5 });
    const pc = pruningPath(ex, ct);
    near(pc.ccpAlphas, e.ca!, 1e-9, "clf alphas");
    near(pc.impurities, e.ci!, 1e-9, "clf impurities");
    const { rules } = exportTreeRules(rt, ["a", "b", "c"]);
    const pred = predictDecisionTree(ex, Xf, rt);
    X.forEach((x, i) => {
      const ok = rules.filter((ru) => ru.conditions.every((c) => {
        const m = /^(\w+) (<=|>) (.+)$/.exec(c)!;
        const v = x[["a", "b", "c"].indexOf(m[1]!)]!;
        return m[2] === "<=" ? v <= Number(m[3]) + 1e-9 : v > Number(m[3]) - 1e-9;
      }));
      expect(ok.length, `row ${i}`).toBe(1);
      expect(Math.abs((ok[0]!.prediction as number) - pred[i]!)).toBeLessThan(1e-6);
    });
  });

  it("random forest max_samples and balanced_subsample: valid, seeded, different from the defaults", () => {
    const base = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 15, seed: 4n });
    const half = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 15, seed: 4n, maxSamples: 0.5 });
    const half2 = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 15, seed: 4n, maxSamples: 0.5 });
    expect(half.nodes).toEqual(half2.nodes);
    expect(half.nodeCount).toBeLessThan(base.nodeCount);
    const bs = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 15, seed: 4n, classWeight: "balanced_subsample" });
    const bal = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 15, seed: 4n, classWeight: "balanced" });
    expect(bs.classProbs).not.toEqual(bal.classProbs);
    const pb = predictRandomForest(ex, Xf, bs).proba!;
    expect(pb.every((v) => v >= 0 && v <= 1)).toBe(true);
    expect(() => fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, bootstrap: false, maxSamples: 0.5 })).toThrow(/bootstrap/);
  });

  it("gradient boosting: sample weights, min_impurity_decrease, exponential loss = sklearn; early stopping truncates", () => {
    const e = ref<Record<string, number[] | number>>(py("models/trees-ext/04.py"));
    near(predictGbmRegressor(ex, Xf, fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 15, maxDepth: 2, sampleWeights: W })), e.rw as number[], 1e-10, "weighted reg");
    near(predictGbmClassifier(ex, Xf, fitGbmClassifier(ex, Xf, YB, P, 2, { nEstimators: 15, maxDepth: 2, sampleWeights: W })).proba, e.bw as number[], 1e-10, "weighted binary");
    near(predictGbmClassifier(ex, Xf, fitGbmClassifier(ex, Xf, YM, P, 3, { nEstimators: 8, maxDepth: 2, sampleWeights: W })).proba, e.mw as number[], 1e-10, "weighted multiclass");
    near(predictGbmRegressor(ex, Xf, fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 15, maxDepth: 3, minImpurityDecrease: 0.05 })), e.mid as number[], 1e-10, "min_impurity_decrease");
    // Exponential loss without weights: the gradient takes only a few distinct values (two at the
    // first stage), so different splits tie exactly and sklearn breaks ties at random. Random sample
    // weights remove the ties, and the models then agree exactly.
    near(predictGbmClassifier(ex, Xf, fitGbmClassifier(ex, Xf, YB, P, 2, { nEstimators: 15, maxDepth: 2, loss: "exponential", sampleWeights: W })).proba, e.exp as number[], 1e-10, "exponential");
    const expLoss = (k: number) => {
      const pr = predictGbmClassifier(ex, Xf, fitGbmClassifier(ex, Xf, YB, P, 2, { nEstimators: k, maxDepth: 2, loss: "exponential" })).proba;
      // exp loss = y·e^{−F} + (1−y)·e^{F} with p = expit(2F) ⇒ e^{F} = √(p/(1−p))
      return YB.reduce((a: number, yv, i) => a + Math.sqrt(yv ? pr[2 * i]! / pr[2 * i + 1]! : pr[2 * i + 1]! / pr[2 * i]!), 0);
    };
    expect(expLoss(20)).toBeLessThan(expLoss(5));
    const es = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 300, maxDepth: 3, learningRate: 0.3, nIterNoChange: 3, validationFraction: 0.2 });
    expect(es.nEstimatorsFitted!).toBeLessThan(300);
    expect(es.nEstimators).toBe(es.nEstimatorsFitted);
    expect(es.importances).toBeUndefined();
    const mf = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 20, maxDepth: 2, maxFeatures: 1, seed: 2n });
    const mf2 = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 20, maxDepth: 2, maxFeatures: 1, seed: 2n });
    expect(predictGbmRegressor(ex, Xf, mf)).toEqual(predictGbmRegressor(ex, Xf, mf2));
  });

  // Step 0 (Tests Completeness Scan): random options have no value-by-value scikit-learn reference (another
  // random generator), so these check properties: valid outputs, the same seed gives the same model, the
  // option changes the model, and seed 0 is used as 0 (G6).
  it("max_features log2 (tree and forest): valid, seeded, different from all features", () => {
    const all = fitDecisionTree(ex, Xf, YR, P, { task: "regressor", maxDepth: 3, maxFeatures: null, seed: 3n });
    const l2a = fitDecisionTree(ex, Xf, YR, P, { task: "regressor", maxDepth: 3, maxFeatures: "log2", seed: 3n });
    const l2b = fitDecisionTree(ex, Xf, YR, P, { task: "regressor", maxDepth: 3, maxFeatures: "log2", seed: 3n });
    expect(predictDecisionTree(ex, Xf, l2a)).toEqual(predictDecisionTree(ex, Xf, l2b));
    expect(predictDecisionTree(ex, Xf, l2a)).not.toEqual(predictDecisionTree(ex, Xf, all));
    const f1 = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 10, seed: 4n, maxFeatures: "log2" });
    const f2 = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 10, seed: 4n, maxFeatures: "log2" });
    expect(predictRandomForest(ex, Xf, f1).proba).toEqual(predictRandomForest(ex, Xf, f2).proba);
    expect(predictRandomForest(ex, Xf, f1).proba!.every((v) => v >= 0 && v <= 1)).toBe(true);
  });

  it("max_features as a fraction (0.5): one feature of three per split, seeded", () => {
    const a = fitRandomForest(ex, Xf, YR, P, { task: "regressor", nEstimators: 10, seed: 5n, maxFeatures: 0.5 });
    const b = fitRandomForest(ex, Xf, YR, P, { task: "regressor", nEstimators: 10, seed: 5n, maxFeatures: 0.5 });
    const all = fitRandomForest(ex, Xf, YR, P, { task: "regressor", nEstimators: 10, seed: 5n, maxFeatures: null });
    expect(predictRandomForest(ex, Xf, a).predictions).toEqual(predictRandomForest(ex, Xf, b).predictions);
    expect(predictRandomForest(ex, Xf, a).predictions).not.toEqual(predictRandomForest(ex, Xf, all).predictions);
  });

  it("forest out-of-bag score: a number in the documented range, equal for the same seed", () => {
    const a = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 30, seed: 6n, oobScore: true });
    const b = fitRandomForest(ex, Xf, YM, P, { task: "classifier", nClasses: 3, nEstimators: 30, seed: 6n, oobScore: true });
    expect(a.oobScore).toBeTypeOf("number");
    expect(a.oobScore!).toBeGreaterThanOrEqual(0);
    expect(a.oobScore!).toBeLessThanOrEqual(1);
    expect(a.oobScore).toBe(b.oobScore);
  });

  it("seed 0 is used as 0, not replaced by the default seed (G6)", () => {
    const z1 = fitRandomForest(ex, Xf, YR, P, { task: "regressor", nEstimators: 8, seed: 0n });
    const z2 = fitRandomForest(ex, Xf, YR, P, { task: "regressor", nEstimators: 8, seed: 0n });
    const one = fitRandomForest(ex, Xf, YR, P, { task: "regressor", nEstimators: 8, seed: 1n });
    expect(predictRandomForest(ex, Xf, z1).predictions).toEqual(predictRandomForest(ex, Xf, z2).predictions);
    expect(predictRandomForest(ex, Xf, z1).predictions).not.toEqual(predictRandomForest(ex, Xf, one).predictions);
  });

  it("gradient boosting: subsample 0.5, max_features sqrt and log2, fraction 0.5: valid, seeded, each different from the default", () => {
    const base = predictGbmRegressor(ex, Xf, fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 20, maxDepth: 2, seed: 2n }));
    for (const o of [{ subsample: 0.5 }, { maxFeatures: "sqrt" as const }, { maxFeatures: "log2" as const }, { maxFeatures: 0.5 }]) {
      const a = predictGbmRegressor(ex, Xf, fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 20, maxDepth: 2, seed: 2n, ...o }));
      const b = predictGbmRegressor(ex, Xf, fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 20, maxDepth: 2, seed: 2n, ...o }));
      expect(a, JSON.stringify(o)).toEqual(b);
      expect(a.every(Number.isFinite), JSON.stringify(o)).toBe(true);
      expect(a, JSON.stringify(o)).not.toEqual(base);
    }
    const c = fitGbmClassifier(ex, Xf, YB, P, 2, { nEstimators: 20, maxDepth: 2, seed: 2n, subsample: 0.5 });
    expect(predictGbmClassifier(ex, Xf, c).proba.every((v) => v >= 0 && v <= 1)).toBe(true);
  });

  it("gradient boosting early stopping: n_iter_no_change 1 (the minimum) and validation fraction 0.3 stop no later than without", () => {
    const full = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 200, maxDepth: 2, learningRate: 0.5, seed: 2n });
    const one = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 200, maxDepth: 2, learningRate: 0.5, seed: 2n, nIterNoChange: 1, validationFraction: 0.3, tol: 0 });
    const one2 = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 200, maxDepth: 2, learningRate: 0.5, seed: 2n, nIterNoChange: 1, validationFraction: 0.3, tol: 0 });
    expect(one.nEstimatorsFitted).toBe(one2.nEstimatorsFitted);
    expect(one.nEstimatorsFitted!).toBeGreaterThanOrEqual(1);
    expect(one.nEstimatorsFitted!).toBeLessThanOrEqual(full.nEstimatorsFitted ?? 200);
    const v1 = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 200, maxDepth: 2, learningRate: 0.5, seed: 2n, nIterNoChange: 3, validationFraction: 0.1, tol: 0 });
    const v3 = fitGbmRegressor(ex, Xf, YR, P, { nEstimators: 200, maxDepth: 2, learningRate: 0.5, seed: 2n, nIterNoChange: 3, validationFraction: 0.3, tol: 0 });
    expect(predictGbmRegressor(ex, Xf, v1), "the validation fraction reaches the fit").not.toEqual(predictGbmRegressor(ex, Xf, v3));
  });
});
