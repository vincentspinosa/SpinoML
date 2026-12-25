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
    { name: "rows with a missing cell → missing", corpus: "edge_missing", columns: ["a", "b"], params: { ...P, method: "mahalanobis", output: "score" } },
  ],
  fuzz: { seed: 32746, count: 60, make: (r) => { const n = 20 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n, { missing: 0, scale: 10 }), b: randomNumbers(r, n, { missing: 0, scale: 10 }) }, columns: ["a", "b"], params: r() < 0.5 ? { ...P, method: "lof", nNeighbors: 3 + Math.floor(r() * 8), output: "both" } : { ...P, method: "mahalanobis", chi2Quantile: 0.9, output: "both" }, split: r() < 0.5 }; } },
});
