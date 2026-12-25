/** k-NN metrics, gradient-boosting importances, PCA standardization, agglomerative metrics + cophenetic correlation, IForest max_features. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import "../../../../src/models/specs";
import { getAlgorithm, resolveAlgorithmParams, type ResolvedTask } from "../../../../src/models/registry";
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
const N = 80;
const P = 4;
const r = rng(31);
const g = () => r() + r() + r() + r() - 2;
const X = Array.from({ length: N }, () => [g() * 2, g() * 30 + 50, g(), r() * 4]);
const YR = X.map((x) => 2 * x[0]! + 0.05 * x[1]! - x[2]! * x[2]! + g() * 0.3);
const YC = YR.map((v) => (v > 2 ? 2 : v > 0 ? 1 : 0));
const Xf = X.flat();

const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};
const HEAD = py("models/models-ext/01.py");
const ref = <T,>(s: string): T => pyRef<T>(HEAD + s, { X, yr: YR, yc: YC });

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("model extensions", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });
  const fit = (id: string, params: Record<string, unknown>, task: ResolvedTask, y?: number[], k?: number) => {
    const s = getAlgorithm(id);
    const out = s.fit(ex, { X: Xf, nFeatures: P, nRows: N, task, ...(y ? { y } : {}), ...(k ? { nClasses: k } : {}) }, resolveAlgorithmParams(s, params));
    return { s, state: out.state };
  };

  it("k-NN with manhattan / chebyshev / cosine = sklearn (predictions and probabilities)", () => {
    const e = ref<Record<string, number[]>>(py("models/models-ext/02.py"));
    const Xq = Xf.slice(0, 30 * P);
    for (const m of ["manhattan", "chebyshev", "cosine"]) {
      const c = fit("knn_classifier", { nNeighbors: 6, metric: m, weights: "distance" }, "multiclass", YC, 3);
      near(c.s.predict(ex, c.state, Xq).proba!, e[`${m}_p`]!, 1e-9, `${m} proba`);
      const rg = fit("knn_regressor", { nNeighbors: 6, metric: m }, "regression", YR);
      near(rg.s.predict(ex, rg.state, Xq).predictions, e[`${m}_r`]!, 1e-12, `${m} reg`);
    }
  });

  // Few stages: in late stages tiny nodes can be split identically by two features, and
  // sklearn breaks such ties with a random feature order (predictions identical, credit differs).
  it("gradient boosting impurity importances = sklearn feature_importances_", () => {
    const e = ref<Record<string, number[]>>(py("models/models-ext/03.py"));
    const names = ["a", "b", "c", "d"];
    const imp = (f: { s: ReturnType<typeof getAlgorithm>; state: unknown }) => Object.values(f.s.introspect!(ex, f.state as never, names).importances as Record<string, number>);
    near(imp(fit("gradient_boosting_regressor", { nEstimators: 10, maxDepth: 3 }, "regression", YR)), e.r!, 1e-9, "GBM reg");
    near(imp(fit("gradient_boosting_classifier", { nEstimators: 3, maxDepth: 2 }, "multiclass", YC, 3)), e.c!, 1e-9, "GBM clf");
    near(imp(fit("gradient_boosting_regressor", { nEstimators: 8, maxDepth: 2, loss: "huber" }, "regression", YR)), e.h!, 1e-9, "GBM huber");
  });

  it("PCA with standardization = StandardScaler + PCA", () => {
    const e = ref<{ z: number[]; r: number[] }>(py("models/models-ext/04.py"));
    const f = fit("pca", { nComponents: "integer", k: 3, standardize: true }, "decomposition");
    near(f.s.predict(ex, f.state, Xf).components!, e.z, 1e-9, "scores");
    near((f.s.introspect!(ex, f.state, ["a", "b", "c", "d"]).explainedVarianceRatio as number[]), e.r, 1e-10, "ratio");
  });

  it("agglomerative with manhattan / cosine = sklearn labels; cophenetic correlation = scipy", () => {
    const e = ref<Record<string, number[] | number>>(py("models/models-ext/05.py"));
    const same = (a: number[], b: number[]) => {
      const m = new Map<number, number>();
      return a.every((v, i) => (m.has(v) ? m.get(v) === b[i] : (m.set(v, b[i]!), true)));
    };
    for (const [link, met] of [["average", "manhattan"], ["complete", "cosine"], ["single", "euclidean"]] as const) {
      const f = fit("agglomerative", { nClusters: 4, linkage: link, metric: met, cophenetic: true }, "clustering");
      const st = f.state as { labels: number[] };
      expect(same(st.labels, e[link + met] as number[]), `${link} ${met} labels`).toBe(true);
      const info = f.s.introspect!(ex, f.state, []);
      expect(info.copheneticCorrelation as number).toBeCloseTo(e[`c_${link}${met}`] as number, 10);
    }
    const w = fit("agglomerative", { nClusters: 4, linkage: "ward", cophenetic: true }, "clustering");
    expect(w.s.introspect!(ex, w.state, []).copheneticCorrelation as number).toBeCloseTo(e.c_ward as number, 10);
  });

  it("Isolation Forest max_features: deterministic, a feature subset per tree", () => {
    const a = fit("isolation_forest", { nEstimators: 30, maxFeatures: 0.5, seed: "3" }, "anomaly");
    const b = fit("isolation_forest", { nEstimators: 30, maxFeatures: 0.5, seed: "3" }, "anomaly");
    const all = fit("isolation_forest", { nEstimators: 30, seed: "3" }, "anomaly");
    const sa = a.s.predict(ex, a.state, Xf).scores!;
    expect(sa).toEqual(b.s.predict(ex, b.state, Xf).scores!);
    expect(sa).not.toEqual(all.s.predict(ex, all.state, Xf).scores!);
    expect(sa.every(Number.isFinite)).toBe(true);
  });
});
