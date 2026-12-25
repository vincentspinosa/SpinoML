/** gradient_boosting_classifier against sklearn.ensemble.GradientBoostingClassifier(subsample=1, max_features=None): scikit-learn's losses, initial values and Newton leaf steps, with exact split selection — predictions and probabilities (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = { nEstimators: 30, learningRate: 0.1, maxDepth: 3, minSamplesSplit: 2, minSamplesLeaf: 1, subsample: 1, maxFeatures: "all", maxFeaturesValue: 1, minImpurityDecrease: 0, nIterNoChange: null, validationFraction: 0.1, tol: 0.0001, seed: "0" };

modelSuite({
  id: "gradient_boosting_classifier",
  reference: "sklearn.ensemble.GradientBoostingClassifier(subsample=1, max_features=None): scikit-learn's losses, initial values and Newton leaf steps, with exact split selection — predictions and probabilities",
  corpus: [
    ...[["bin_medium", "binary"], ["bin_small", "binary"], ["clusters", "multiclass"], ["multi_small", "multiclass"]].flatMap(([corpus, task]) => (task === "binary" ? ["log_loss", "exponential"] : ["log_loss"]).flatMap((loss) => [false, true].map((short) => ({ name: `${corpus}, ${loss}${short ? ", depth 2, rate 0.3" : ""}`, corpus: corpus!, task: task as never, params: { ...P, loss, ...(short ? { maxDepth: 2, learningRate: 0.3 } : {}) }, split: true, rows: "test" as const, compare: ["predictions" as const, "proba" as const] })))),
  ],
  edge: [
    { name: "min samples per split 10, per leaf 5", corpus: "bin_medium", task: "binary", params: { ...P, loss: "log_loss", minSamplesSplit: 10, minSamplesLeaf: 5 }, compare: ["predictions", "proba"] },
    { name: "min impurity decrease 0.01", corpus: "bin_medium", task: "binary", params: { ...P, loss: "log_loss", minImpurityDecrease: 0.01 }, compare: ["predictions", "proba"] },
    { name: "a constant feature", data: { const: [3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5], x: [0.1, 1.2, -0.4, 2.2, 0.3, -1.1, 1.9, 2.5], y: ["n", "y", "n", "y", "n", "n", "y", "y"] }, task: "binary", params: { ...P, loss: "log_loss" }, compare: ["predictions", "proba"] },
    { name: "extreme magnitudes (1e±30: scikit-learn trees work in float32)", data: { a: [1e30, 2e30, 3e30, 4e30, 5e30, 6e30, 7e30, 8e30], b: [3e-30, 1e-30, 4e-30, 1e-30, 5e-30, 9e-30, 2e-30, 6e-30], y: ["n", "n", "n", "y", "n", "y", "y", "y"] }, task: "binary", params: { ...P, loss: "log_loss" }, compare: ["predictions", "proba"], tol: 1e-6 },
    { name: "one stage", corpus: "bin_small", task: "binary", params: { ...P, loss: "log_loss", nEstimators: 1 }, compare: ["predictions", "proba"] },
  ],
  fuzz: { seed: 63825, count: 30, make: (r) => { const n = 20 + Math.floor(r() * 60); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v, i) => (i % 3 === 0 ? "u" : i % 3 === 1 ? "v" : Math.sin(3 * v) + r() > 0.5 ? "u" : "v")) }, task: "binary", params: { ...P, loss: "log_loss", nEstimators: 5 + Math.floor(r() * 20) }, split: true, rows: "test", compare: ["predictions", "proba"] }; } },
});
