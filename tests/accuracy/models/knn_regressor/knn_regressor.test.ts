/** knn_regressor against sklearn.neighbors.KNeighborsRegressor(algorithm='brute') on tie-free data (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

modelSuite({
  id: "knn_regressor",
  reference: "sklearn.neighbors.KNeighborsRegressor(algorithm='brute') on tie-free data",
  corpus: [
    ...[["reg_medium", "regression"], ["reg_small", "regression"], ["bin_medium", "binary"], ["multi_small", "multiclass"]].filter(([, t]) => t === "regression").flatMap(([corpus, task]) => [[5, "uniform", "minkowski", 2], [3, "distance", "manhattan", 1], [7, "uniform", "chebyshev", 2], [4, "distance", "minkowski", 3], [6, "uniform", "cosine", 2]].map(([nNeighbors, weights, metric, p], k) => ({ name: `${corpus}, k ${nNeighbors}, ${weights}, ${metric}${metric === "minkowski" ? " p " + p : ""}`, corpus: corpus!, task: task as never, params: { nNeighbors, weights, metric, p, algorithm: "brute", leafSize: 30 }, split: k % 2 === 0, compare: ["predictions" as const], rows: "test" as const }))),
  ],
  edge: [
    { name: "k equal to the training rows", corpus: "reg_small", task: "regression", params: { nNeighbors: 21, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }, split: true, compare: ["predictions"] },
  ],
  fuzz: { seed: 82273, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v) => v * v + r()) }, task: "regression", params: { nNeighbors: 1 + Math.floor(r() * 6), weights: r() < 0.5 ? "uniform" : "distance", metric: ["euclidean", "manhattan", "chebyshev"][Math.floor(r() * 3)]!, p: 2, algorithm: "brute", leafSize: 30 }, split: true, compare: ["predictions"], rows: "test" }; } },
});
