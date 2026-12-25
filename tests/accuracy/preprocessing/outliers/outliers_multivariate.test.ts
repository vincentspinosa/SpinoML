/** outliers_multivariate against LocalOutlierFactor as scikit-learn computes it (tied neighbours → lower row index: scikit-learn leaves ties unspecified) / EmpiricalCovariance.mahalanobis on the training rows; Isolation Forest (random trees) not compared value by value (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

const P = { method: "lof", contamination: null as number | null, nNeighbors: 20, chi2Quantile: 0.975, nEstimators: 100, seed: "0", output: "flag" };

opSuite({
  op: "outliers_multivariate",
  reference: "LocalOutlierFactor as scikit-learn computes it (tied neighbours → lower row index: scikit-learn leaves ties unspecified) / EmpiricalCovariance.mahalanobis on the training rows; Isolation Forest (random trees) not compared value by value",
  script: "preprocessing/ops2.py",
  tol: 1e-10,
  corpus: [
    ...["reg_small", "diabetes", "wine", "clusters", "anomaly"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)).slice(0, 3); return [
      { name: `${corpus}, LOF k = 10, flag and score`, corpus, load: names, columns: names, params: { ...P, method: "lof", nNeighbors: 10, output: "both" } },
      { name: `${corpus}, LOF k = 5, contamination 0.1, 70/30 split`, corpus, load: names, columns: names, params: { ...P, method: "lof", nNeighbors: 5, contamination: 0.1, output: "both" }, split: true },
      { name: `${corpus}, Mahalanobis, 70/30 split`, corpus, load: names, columns: names, params: { ...P, method: "mahalanobis", output: "both" }, split: true },
    ]; }),
  ],
  edge: [
    { name: "contamination 0.5 (the maximum)", corpus: "reg_small", load: ["x1", "x2", "x3"], columns: ["x1", "x2", "x3"], params: { ...P, method: "lof", nNeighbors: 10, contamination: 0.5, output: "both" } },
    { name: "LOF k = 1", corpus: "reg_small", load: ["x1", "x2", "x3"], columns: ["x1", "x2", "x3"], params: { ...P, method: "lof", nNeighbors: 1, output: "both" } },
    { name: "Mahalanobis χ² quantile 0.5 (the minimum)", corpus: "diabetes", load: ["age", "bmi", "bp"], columns: ["age", "bmi", "bp"], params: { ...P, method: "mahalanobis", chi2Quantile: 0.5, output: "both" } },
    { name: "Mahalanobis χ² quantile 0.99999 (the maximum)", corpus: "diabetes", load: ["age", "bmi", "bp"], columns: ["age", "bmi", "bp"], params: { ...P, method: "mahalanobis", chi2Quantile: 0.99999, output: "both" } },
    { name: "a constant column (singular covariance) → refused", corpus: "edge_constant", columns: ["const", "x"], params: { ...P, method: "mahalanobis", output: "score" }, refuse: /singular/i },
    { name: "one training row (no covariance) → refused", data: { a: [1], b: [2] }, columns: ["a", "b"], params: { ...P, method: "mahalanobis", output: "score" }, refuse: /singular|row|undefined/i },
    { name: "extreme magnitudes (LOF)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 9e150], b: [1e-150, 2e-150, 3e-150, 4e-150, 5e-150, 1e-149] }, columns: ["a", "b"], params: { ...P, method: "lof", nNeighbors: 2, output: "both" } },
    { name: "rows with a missing cell → missing", corpus: "edge_missing", columns: ["a", "b"], params: { ...P, method: "mahalanobis", output: "score" } },
  ],
  fuzz: { seed: 32746, count: 60, make: (r) => { const n = 20 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n, { missing: 0, scale: 10 }), b: randomNumbers(r, n, { missing: 0, scale: 10 }) }, columns: ["a", "b"], params: r() < 0.5 ? { ...P, method: "lof", nNeighbors: 3 + Math.floor(r() * 8), output: "both" } : { ...P, method: "mahalanobis", chi2Quantile: 0.9, output: "both" }, split: r() < 0.5 }; } },
});
