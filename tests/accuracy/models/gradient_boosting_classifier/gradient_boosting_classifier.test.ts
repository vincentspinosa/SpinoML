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
    { name: "one stage", corpus: "bin_small", task: "binary", params: { ...P, loss: "log_loss", nEstimators: 1 }, compare: ["predictions", "proba"] },
  ],
  fuzz: { seed: 63825, count: 30, make: (r) => { const n = 20 + Math.floor(r() * 60); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v, i) => (i % 3 === 0 ? "u" : i % 3 === 1 ? "v" : Math.sin(3 * v) + r() > 0.5 ? "u" : "v")) }, task: "binary", params: { ...P, loss: "log_loss", nEstimators: 5 + Math.floor(r() * 20) }, split: true, rows: "test", compare: ["predictions", "proba"] }; } },
});
