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
    { name: "one stage", corpus: "reg_small", task: "regression", params: { ...P, loss: "squared_error", alpha: 0.9, nEstimators: 1 }, compare: ["predictions"] },
  ],
  fuzz: { seed: 83885, count: 30, make: (r) => { const n = 20 + Math.floor(r() * 60); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v) => Math.sin(3 * v) + r()) }, task: "regression", params: { ...P, loss: ["squared_error", "absolute_error", "huber", "quantile"][Math.floor(r() * 4)]!, alpha: 0.7, nEstimators: 5 + Math.floor(r() * 20) }, split: true, rows: "test", compare: ["predictions"] }; } },
});
