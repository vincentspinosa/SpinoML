/** gradient_boosting_regressor against sklearn.ensemble.GradientBoostingRegressor(subsample=1, max_features=None): scikit-learn's losses, initial values and leaf updates, with exact split selection (gradients like sign(y − F) make gains tie exactly; scikit-learn lets rounding choose) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = { nEstimators: 30, learningRate: 0.1, maxDepth: 3, minSamplesSplit: 2, minSamplesLeaf: 1, subsample: 1, maxFeatures: "all", maxFeaturesValue: 1, minImpurityDecrease: 0, nIterNoChange: null, validationFraction: 0.1, tol: 0.0001, seed: "0" };

modelSuite({
  id: "gradient_boosting_regressor",
  reference: "sklearn.ensemble.GradientBoostingRegressor(subsample=1, max_features=None): scikit-learn's losses, initial values and leaf updates, with exact split selection (gradients like sign(y − F) make gains tie exactly; scikit-learn lets rounding choose)",
  corpus: [
    ...[["reg_medium", "regression"], ["diabetes", "regression"], ["reg_small", "regression"]].flatMap(([corpus]) => (["squared_error", "absolute_error", "huber", "quantile"] as const).map((loss, k) => ({ name: `${corpus}, ${loss}${k % 2 ? ", depth 2, rate 0.3" : ""}`, corpus: corpus!, task: "regression" as const, params: { ...P, loss, alpha: 0.8, ...(k % 2 ? { maxDepth: 2, learningRate: 0.3 } : {}) }, split: true, rows: "test" as const, compare: ["predictions" as const] }))),
  ],
  edge: [
    { name: "min samples per split 10, per leaf 5", corpus: "reg_medium", task: "regression", params: { ...P, loss: "squared_error", alpha: 0.9, minSamplesSplit: 10, minSamplesLeaf: 5 }, compare: ["predictions"] },
    { name: "min impurity decrease 0.01", corpus: "reg_medium", task: "regression", params: { ...P, loss: "squared_error", alpha: 0.9, minImpurityDecrease: 0.01 }, compare: ["predictions"] },
    { name: "a constant feature", corpus: "edge_constant", features: ["const", "x"], target: "y", task: "regression", params: { ...P, loss: "squared_error", alpha: 0.9 }, compare: ["predictions"] },
    { name: "one training row", data: { a: [2], b: [5], y: [3] }, task: "regression", params: { ...P, loss: "squared_error", alpha: 0.9 }, compare: ["predictions"] },
    { name: "extreme magnitudes (1e±30: scikit-learn trees work in float32)", data: { a: [1e30, 2e30, 3e30, 4e30, 5e30, 6e30, 7e30, 8e30], b: [3e-30, 1e-30, 4e-30, 1e-30, 5e-30, 9e-30, 2e-30, 6e-30], y: [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1] }, task: "regression", params: { ...P, loss: "squared_error", alpha: 0.9 }, compare: ["predictions"], tol: 1e-6 },
    { name: "one stage", corpus: "reg_small", task: "regression", params: { ...P, loss: "squared_error", alpha: 0.9, nEstimators: 1 }, compare: ["predictions"] },
  ],
  fuzz: { seed: 83885, count: 30, make: (r) => { const n = 20 + Math.floor(r() * 60); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v) => Math.sin(3 * v) + r()) }, task: "regression", params: { ...P, loss: ["squared_error", "absolute_error", "huber", "quantile"][Math.floor(r() * 4)]!, alpha: 0.7, nEstimators: 5 + Math.floor(r() * 20) }, split: true, rows: "test", compare: ["predictions"] }; } },
});
