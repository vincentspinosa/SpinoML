/** random_forest_regressor against sklearn.ensemble.RandomForestRegressor(bootstrap=False, max_features=None): the deterministic forest (every tree the same CART tree; the random variants are compared by convergence in A3) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const CRIT = "squared_error";
const P = { nEstimators: 4, criterion: CRIT, maxDepth: null as number | null, minSamplesSplit: 2, minSamplesLeaf: 1, minImpurityDecrease: 0, maxLeafNodes: null as number | null, minWeightFractionLeaf: 0, maxFeatures: "all", maxFeaturesValue: 1, splitter: "best", ccpAlpha: 0, bootstrap: false, oobScore: false, maxSamples: null, seed: "0" };

modelSuite({
  id: "random_forest_regressor",
  reference: "sklearn.ensemble.RandomForestRegressor(bootstrap=False, max_features=None): the deterministic forest (every tree the same CART tree; the random variants are compared by convergence in A3)",
  corpus: [
    ...[["reg_medium", "regression"], ["diabetes", "regression"], ["reg_small", "regression"]].flatMap(([corpus, task]) => ["squared_error", "absolute_error"].filter((criterion) => (criterion !== "poisson" || corpus === "diabetes") && (criterion !== "absolute_error" || corpus !== "reg_medium") && (criterion === "absolute_error" || corpus !== "reg_small")).flatMap((criterion) => ([["depth 3", { maxDepth: 3 }], ["depth 6, min leaf 5", { maxDepth: 6, minSamplesLeaf: 5 }], ["8 leaves (best first)", { maxLeafNodes: 8 }], ["full depth, min split 10", { minSamplesSplit: 10 }], ["cost-complexity pruning", { ccpAlpha: 5 }]] as Array<[string, Record<string, unknown>]>).filter(([label]) => !(criterion === "absolute_error" && (label.startsWith("cost") || label.startsWith("8 leaves")))).map(([label, v], k) => ({ name: `${corpus}, ${criterion}, ${label}${criterion === "absolute_error" ? " (exact MAE CART: scikit-learn lets rounding pick among equal-cost splits)" : ""}`, corpus: corpus!, task: task as never, params: { ...P, criterion, ...v }, split: true, weighted: false, rows: (label.startsWith("full") || label.startsWith("cost") || (corpus !== "reg_medium" && !label.startsWith("depth 3")) ? "train" : "test") as "train" | "test", compare: ["predictions" as const], ...(criterion !== "absolute_error" ? { anySeed: 50 } : {}) })))),
  ],
  edge: [
    { name: "one tree (training rows)", corpus: "reg_small", task: "regression", params: { ...P, nEstimators: 1 }, split: true, rows: "train", compare: ["predictions"] },
  ],
  fuzz: { seed: 86590, count: 30, make: (r) => { const n = 20 + Math.floor(r() * 60); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v) => (v > 0 ? 3 : 0) + r()) }, task: "regression", params: { ...P, maxDepth: 1 + Math.floor(r() * 4) }, split: true, rows: "train", compare: ["predictions"] }; } },
});
