/** select_univariate against sklearn.feature_selection.SelectKBest / SelectPercentile / SelectFpr / SelectFdr / SelectFwe with f_regression, f_classif, chi2, mutual_info_* on the training rows (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "select_univariate",
  reference: "sklearn.feature_selection.SelectKBest / SelectPercentile / SelectFpr / SelectFdr / SelectFwe with f_regression, f_classif, chi2, mutual_info_* on the training rows",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["f_regression", "k_best", "diabetes"], ["f_regression", "fdr", "reg_medium"], ["f_regression", "percentile", "reg_small"], ["f_classif", "k_best", "wine"], ["f_classif", "fwe", "iris"], ["chi2", "k_best", "wine"], ["chi2", "fpr", "iris"], ["mutual_info_regression", "k_best", "reg_medium"], ["mutual_info_classif", "percentile", "clusters"]].map(([score, mode, corpus]) => { const names = Object.keys(corpusData(corpus!)); return { name: `${corpus}, ${score}, ${mode}`, corpus: corpus!, columns: names.slice(0, -1), params: { score, mode, k: 3, percentile: 40, alpha: 0.01, nNeighbors: 3, discreteFeatures: false }, roles: { [names.at(-1)!]: "target" }, split: mode === "k_best" }; }),
  ],
  edge: [
    { name: "k larger than the features", corpus: "reg_small", columns: ["x1", "x2"], params: { score: "f_regression", mode: "k_best", k: 10, percentile: 10, alpha: 0.05, nNeighbors: 3, discreteFeatures: false }, roles: { y: "target" } },
  ],
  fuzz: { seed: 31793, count: 40, make: (r) => { const n = 20 + Math.floor(r() * 40); const cols = Array.from({ length: 4 }, () => randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]); const w = cols.map(() => (r() < 0.5 ? 0 : (r() - 0.5) * 4)); const y = Array.from({ length: n }, (_, i) => cols.reduce((s, c, k) => s + w[k]! * c[i]!, 0) + (r() - 0.5)); return { name: "", data: { f1: cols[0]!, f2: cols[1]!, f3: cols[2]!, f4: cols[3]!, y }, columns: ["f1", "f2", "f3", "f4"], params: { score: "f_regression", mode: ["k_best", "percentile", "fpr", "fdr", "fwe"][Math.floor(r() * 5)]!, k: 1 + Math.floor(r() * 3), percentile: 50, alpha: 0.05, nNeighbors: 3, discreteFeatures: false }, roles: { y: "target" } }; } },
});
