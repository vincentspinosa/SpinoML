/** isolation_forest against sklearn.ensemble.IsolationForest by convergence: with 3000 random trees per side, both anomaly scores (−score_samples) approach the same expectation; the Monte-Carlo error is ~0.003, tolerance 0.015 (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

modelSuite({
  id: "isolation_forest",
  reference: "sklearn.ensemble.IsolationForest by convergence: with 3000 random trees per side, both anomaly scores (−score_samples) approach the same expectation; the Monte-Carlo error is ~0.003, tolerance 0.015",
  tol: 0.015,
  corpus: [
    ...[["anomaly", 256], ["clusters", 256], ["reg_medium", 128], ["diabetes", 64], ["wine", 32], ["breast_cancer", 128]].flatMap(([corpus, maxSamples]) => [1, 0.5].map((maxFeatures) => ({ name: `${corpus}, ${maxSamples} samples per tree, features ${maxFeatures}`, corpus: corpus as string, task: "anomaly" as const, features: Object.keys(corpusTable(corpus as string)).slice(0, 4), params: { nEstimators: 3000, maxSamples, contamination: null, bootstrap: false, maxFeatures, seed: "4" }, compare: ["scores" as const] }))),
  ],
  edge: [
    { name: "bootstrap samples", corpus: "anomaly", task: "anomaly", features: ["x1", "x2"], params: { nEstimators: 3000, maxSamples: 128, contamination: null, bootstrap: true, maxFeatures: 1, seed: "4" }, compare: ["scores"] },
  ],
});
