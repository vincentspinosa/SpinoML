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
    { name: "two folds", corpus: "multi_small", task: "multiclass", params: { ...P, method: "isotonic", cvFolds: 2 }, compare: ["proba"] },
  ],
});
