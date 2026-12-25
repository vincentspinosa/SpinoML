/** outliers_multivariate_remove against sklearn LocalOutlierFactor / EmpiricalCovariance.mahalanobis (Isolation Forest: random trees, no value-level reference) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

const P = { method: "lof", contamination: null as number | null, nNeighbors: 20, chi2Quantile: 0.975, nEstimators: 100, seed: "0" };

opSuite({
  op: "outliers_multivariate_remove",
  reference: "sklearn.neighbors.LocalOutlierFactor (factor > 1.5, or contamination) / sklearn.covariance.EmpiricalCovariance.mahalanobis > χ²_p(q), on the training rows",
  corpus: [
    ...["reg_small", "diabetes", "wine", "clusters", "anomaly"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 3);
      return [
        { name: `${corpus}, LOF k = 20`, corpus, columns: names, params: P },
        { name: `${corpus}, LOF k = 5, contamination 0.1, 70/30 split`, corpus, columns: names, params: { ...P, nNeighbors: 5, contamination: 0.1 }, split: true },
        { name: `${corpus}, Mahalanobis χ² 0.975`, corpus, columns: names, params: { ...P, method: "mahalanobis" } },
        { name: `${corpus}, Mahalanobis χ² 0.9, 70/30 split`, corpus, columns: names, params: { ...P, method: "mahalanobis", chi2Quantile: 0.9 }, split: true },
      ];
    }),
  ],
  edge: [
    { name: "contamination 0.5 (the maximum)", corpus: "reg_small", columns: ["x1", "x2", "x3"], params: { ...P, nNeighbors: 10, contamination: 0.5 } },
    { name: "LOF k = 1", corpus: "reg_small", columns: ["x1", "x2", "x3"], params: { ...P, nNeighbors: 1 } },
    { name: "Mahalanobis χ² quantile 0.5 (the minimum)", corpus: "diabetes", columns: ["age", "bmi", "bp"], params: { ...P, method: "mahalanobis", chi2Quantile: 0.5 } },
    { name: "Mahalanobis χ² quantile 0.99999 (the maximum)", corpus: "diabetes", columns: ["age", "bmi", "bp"], params: { ...P, method: "mahalanobis", chi2Quantile: 0.99999 } },
    { name: "a constant column (singular covariance) → refused", corpus: "edge_constant", columns: ["const", "x"], params: { ...P, method: "mahalanobis" }, refuse: /singular/i },
    { name: "one training row (no covariance) → refused", data: { a: [1], b: [2] }, columns: ["a", "b"], params: { ...P, method: "mahalanobis" }, refuse: /singular|row|undefined/i },
    { name: "one column", corpus: "anomaly", columns: ["x1"], params: { ...P, method: "mahalanobis" } },
    { name: "k larger than the rows", corpus: "reg_small", columns: ["x1", "x2"], params: { ...P, nNeighbors: 50 } },
  ],
  fuzz: { seed: 7727, count: 100, make: (r) => { const n = 25 + Math.floor(r() * 40); return { name: "", data: { a: randomNumbers(r, n, { missing: 0, scale: 10 }), b: randomNumbers(r, n, { missing: 0, scale: 10 }) }, columns: ["a", "b"], params: r() < 0.5 ? { ...P, nNeighbors: 3 + Math.floor(r() * 10) } : { ...P, method: "mahalanobis" }, split: r() < 0.5 }; } },
});
