/** decision_tree_regressor against sklearn.tree.DecisionTreeRegressor (splitter='best', every feature; tie-free data, so no gain ties) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const CRIT = "squared_error";
const P = { criterion: CRIT, maxDepth: null as number | null, minSamplesSplit: 2, minSamplesLeaf: 1, minImpurityDecrease: 0, maxLeafNodes: null as number | null, minWeightFractionLeaf: 0, maxFeatures: "all", maxFeaturesValue: 1, splitter: "best", ccpAlpha: 0, seed: "0" };

modelSuite({
  id: "decision_tree_regressor",
  reference: "sklearn.tree.DecisionTreeRegressor (splitter='best', every feature; tie-free data, so no gain ties)",
  corpus: [
    ...[["reg_medium", "regression"], ["diabetes", "regression"], ["reg_small", "regression"]].flatMap(([corpus, task]) => ["squared_error", "absolute_error", "poisson"].filter((criterion) => (criterion !== "poisson" || corpus === "diabetes") && (criterion !== "absolute_error" || corpus !== "reg_medium") && (criterion === "absolute_error" || corpus !== "reg_small")).flatMap((criterion) => ([["depth 3", { maxDepth: 3 }], ["depth 6, min leaf 5", { maxDepth: 6, minSamplesLeaf: 5 }], ["8 leaves (best first)", { maxLeafNodes: 8 }], ["full depth, min split 10", { minSamplesSplit: 10 }], ["cost-complexity pruning", { ccpAlpha: 5 }]] as Array<[string, Record<string, unknown>]>).filter(([label]) => !(criterion === "absolute_error" && (label.startsWith("cost") || label.startsWith("8 leaves")))).map(([label, v], k) => ({ name: `${corpus}, ${criterion}, ${label}${criterion === "absolute_error" ? " (exact MAE CART: scikit-learn lets rounding pick among equal-cost splits)" : ""}`, corpus: corpus!, task: task as never, params: { ...P, criterion, ...v }, split: true, weighted: false, rows: (label.startsWith("full") || label.startsWith("cost") || (corpus !== "reg_medium" && !label.startsWith("depth 3")) ? "train" : "test") as "train" | "test", compare: ["predictions" as const], ...(criterion !== "absolute_error" ? { anySeed: 50 } : {}) })))),
  ],
  edge: [
    { name: "one row per leaf (training rows)", corpus: "reg_small", task: "regression", params: P, split: true, rows: "train", compare: ["predictions"] },
    { name: "constant target", data: { a: [1, 2, 3, 4], y: [5, 5, 5, 5] }, task: "regression", params: P, compare: ["predictions"] },
  ],
  fuzz: { seed: 67479, count: 40, make: (r) => { const n = 20 + Math.floor(r() * 60); const a = randomNumbers(r, n, { missing: 0 }) as number[]; const b = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b, y: a.map((v, i) => (v > 0 ? 3 : 0) + b[i]! * b[i]! + r()) }, task: "regression", params: { ...P, maxDepth: 1 + Math.floor(r() * 5), criterion: "squared_error" }, split: true, rows: "test", compare: ["predictions"], anySeed: 50 }; } },
});
