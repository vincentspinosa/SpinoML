/** calibrated against sklearn.calibration.CalibratedClassifierCV(KNeighborsClassifier, method, cv=StratifiedKFold (unshuffled), ensemble) — calibrated probabilities (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = { baseAlgorithm: "knn_classifier", baseParams: JSON.stringify({ nNeighbors: 7, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }), method: "sigmoid", cvFolds: 5, ensemble: true };

modelSuite({
  id: "calibrated",
  reference: "sklearn.calibration.CalibratedClassifierCV(KNeighborsClassifier, method, cv=StratifiedKFold (unshuffled), ensemble) — calibrated probabilities",
  tol: 1e-6,
  corpus: [
    ...[["bin_medium", "binary"], ["bin_small", "binary"], ["clusters", "multiclass"]].flatMap(([corpus, task]) => (["sigmoid", "isotonic"] as const).flatMap((method) => [true, false].map((ensemble) => ({ name: `${corpus}, ${method}, ${ensemble ? "ensemble" : "one calibrator"}`, corpus: corpus!, task: task as never, params: { ...P, method, ensemble, cvFolds: corpus === "bin_small" ? 3 : 5 }, split: true, compare: ["proba" as const] })))),
  ],
  edge: [
    { name: "a constant feature", data: { const: [3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5], x: [0.1, 1.2, -0.4, 2.2, 0.3, -1.1, 1.9, 2.5], y: ["n", "y", "n", "y", "n", "n", "y", "y"] }, task: "binary", params: { ...P, cvFolds: 2, baseParams: JSON.stringify({ nNeighbors: 3, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }) }, compare: ["proba"] },
    { name: "extreme magnitudes (1e±150)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [3e-150, 1e-150, 4e-150, 1e-150, 5e-150, 9e-150, 2e-150, 6e-150], y: ["n", "n", "n", "y", "n", "y", "y", "y"] }, task: "binary", params: { ...P, cvFolds: 2, baseParams: JSON.stringify({ nNeighbors: 3, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }) }, compare: ["proba"], tol: 1e-6 },
    { name: "two folds", corpus: "multi_small", task: "multiclass", params: { ...P, method: "isotonic", cvFolds: 2 }, compare: ["proba"] },
  ],
});
