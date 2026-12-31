/** calibrated against sklearn.calibration.CalibratedClassifierCV(LogisticRegression, method, cv=StratifiedKFold (unshuffled), ensemble) — calibrated probabilities. Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite } from "../models.shared";

const P = { baseAlgorithm: "logistic_regression", baseParams: JSON.stringify({ C: 1, tol: 1e-12, maxIter: 100000 }), method: "sigmoid", cvFolds: 5, ensemble: true };

modelSuite({
  id: "calibrated",
  reference: "sklearn.calibration.CalibratedClassifierCV(LogisticRegression, method, cv=StratifiedKFold (unshuffled), ensemble) — calibrated probabilities",
  tol: 1e-6,
  corpus: [
    ...[["bin_medium", "binary"], ["bin_small", "binary"], ["clusters", "multiclass"]].flatMap(([corpus, task]) => (["sigmoid", "isotonic"] as const).flatMap((method) => [true, false].map((ensemble) => ({ name: `${corpus}, ${method}, ${ensemble ? "ensemble" : "one calibrator"}`, corpus: corpus!, task: task as never, params: { ...P, method, ensemble, cvFolds: corpus === "bin_small" ? 3 : 5 }, split: true, compare: ["proba" as const] })))),
  ],
  edge: [
    { name: "a constant feature", data: { const: [3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5], x: [0.1, 1.2, -0.4, 2.2, 0.3, -1.1, 1.9, 2.5], y: ["n", "y", "n", "y", "n", "n", "y", "y"] }, task: "binary", params: { ...P, cvFolds: 2, baseParams: JSON.stringify({ C: 0.5, tol: 1e-12, maxIter: 100000 }) }, compare: ["proba"] },
    { name: "very different scales (1e3 and 1e-3)", data: { a: [1e3, 2e3, 3e3, 4e3, 5e3, 6e3, 7e3, 8e3], b: [3e-3, 1e-3, 4e-3, 1e-3, 5e-3, 9e-3, 2e-3, 6e-3], y: ["n", "n", "n", "y", "n", "y", "y", "y"] }, task: "binary", params: { ...P, cvFolds: 2, baseParams: JSON.stringify({ C: 0.5, tol: 1e-12, maxIter: 100000 }) }, compare: ["proba"], tol: 1e-6 },
    { name: "two folds", corpus: "multi_small", task: "multiclass", params: { ...P, method: "isotonic", cvFolds: 2 }, compare: ["proba"] },
  ],
});
