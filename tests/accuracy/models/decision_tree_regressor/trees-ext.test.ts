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
});
