/** random_forest_classifier against sklearn.ensemble.RandomForestClassifier(bootstrap=False, max_features=None): the deterministic forest (every tree the same CART tree; the random variants are compared by convergence in A3) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const CRIT = "gini";
const P = { ...({ nEstimators: 4, criterion: CRIT, maxDepth: null as number | null, minSamplesSplit: 2, minSamplesLeaf: 1, minImpurityDecrease: 0, maxLeafNodes: null as number | null, minWeightFractionLeaf: 0, maxFeatures: "all", maxFeaturesValue: 1, splitter: "best", ccpAlpha: 0, bootstrap: false, oobScore: false, maxSamples: null, seed: "0" }), maxFeatures: "all", classWeight: "none" };

modelSuite({
  id: "random_forest_classifier",
  reference: "sklearn.ensemble.RandomForestClassifier(bootstrap=False, max_features=None): the deterministic forest (every tree the same CART tree; the random variants are compared by convergence in A3)",
  corpus: [
    ...[["bin_medium", "binary"], ["clusters", "multiclass"], ["multi_small", "multiclass"]].flatMap(([corpus, task]) => ["gini", "entropy"].filter((criterion) => (criterion !== "poisson" || corpus === "diabetes") && (criterion !== "absolute_error" || corpus !== "reg_medium") && (criterion === "absolute_error" || corpus !== "reg_small")).flatMap((criterion) => ([["depth 3", { maxDepth: 3 }], ["depth 6, min leaf 5", { maxDepth: 6, minSamplesLeaf: 5 }], ["8 leaves (best first)", { maxLeafNodes: 8 }], ["full depth, min split 10", { minSamplesSplit: 10 }], ["min impurity decrease 0.01", { minImpurityDecrease: 0.01 }]] as Array<[string, Record<string, unknown>]>).filter(([label]) => !(criterion === "absolute_error" && (label.startsWith("cost") || label.startsWith("8 leaves")))).map(([label, v], k) => ({ name: `${corpus}, ${criterion}, ${label} (weighted)`, corpus: corpus!, task: task as never, params: { ...P, criterion, ...v }, split: true, weighted: true, rows: "train" as const, compare: ["predictions" as const, "proba" as const] })))),
  ],
  edge: [
    { name: "at most 2 leaves per tree (the minimum)", corpus: "bin_medium", task: "binary", params: { ...P, maxLeafNodes: 2 }, split: true, weighted: true, compare: ["predictions", "proba"] },
    { name: "min weight fraction per leaf 0.5 (the maximum)", corpus: "bin_medium", task: "binary", params: { ...P, minWeightFractionLeaf: 0.5 }, split: true, weighted: true, compare: ["predictions", "proba"] },
    { name: "balanced class weights (no bootstrap: deterministic)", corpus: "edge_imbalance", task: "binary", params: { ...P, maxDepth: 4, classWeight: "balanced" }, split: true, weighted: true, rows: "train", compare: ["predictions", "proba"] },
    { name: "a constant feature", data: { const: [3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5], x: [0.1, 1.2, -0.4, 2.2, 0.3, -1.1, 1.9, 2.5], y: ["n", "y", "n", "y", "n", "n", "y", "y"] }, task: "binary", params: { ...P }, compare: ["predictions", "proba"] },
    { name: "extreme magnitudes (1e±30: scikit-learn trees work in float32)", data: { a: [1e30, 2e30, 3e30, 4e30, 5e30, 6e30, 7e30, 8e30], b: [3e-30, 1e-30, 4e-30, 1e-30, 5e-30, 9e-30, 2e-30, 6e-30], y: ["n", "n", "n", "y", "n", "y", "y", "y"] }, task: "binary", params: { ...P }, compare: ["predictions", "proba"], tol: 1e-6 },
    { name: "one tree", corpus: "bin_small", task: "binary", params: { ...P, nEstimators: 1 }, split: true, weighted: true, rows: "train", compare: ["predictions", "proba"] },
  ],
  fuzz: { seed: 87544, count: 30, make: (r) => { const n = 20 + Math.floor(r() * 60); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v, i) => (i % 3 === 0 ? "u" : i % 3 === 1 ? "v" : v + r() > 0 ? "u" : "v")) }, task: "binary", params: { ...P, maxDepth: 1 + Math.floor(r() * 4) }, split: true, weighted: true, rows: "train", compare: ["predictions", "proba"] }; } },
});
