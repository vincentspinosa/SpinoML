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
    { name: "Minkowski p = 1 (the minimum)", corpus: "reg_small", task: "regression", params: { nNeighbors: 5, weights: "distance", metric: "minkowski", p: 1, algorithm: "brute", leafSize: 30 }, split: true, compare: ["predictions"] },
    { name: "tied distances (lower row index first)", data: { a: [0, 2, -2, 4, -4, 1], y: [1, 2, 3, 4, 5, 6] }, task: "regression", params: { nNeighbors: 2, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }, compare: ["predictions"] },
    { name: "a constant feature", corpus: "edge_constant", features: ["const", "x"], target: "y", task: "regression", params: { nNeighbors: 1, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }, compare: ["predictions"] },
    { name: "one training row", data: { a: [2], b: [5], y: [3] }, task: "regression", params: { nNeighbors: 1, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }, compare: ["predictions"] },
    { name: "extreme magnitudes (1e±150)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [3e-150, 1e-150, 4e-150, 1e-150, 5e-150, 9e-150, 2e-150, 6e-150], y: [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1] }, task: "regression", params: { nNeighbors: 1, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }, compare: ["predictions"], tol: 1e-6 },
    { name: "k equal to the training rows", corpus: "reg_small", task: "regression", params: { nNeighbors: 21, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }, split: true, compare: ["predictions"] },
  ],
  fuzz: { seed: 82273, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v) => v * v + r()) }, task: "regression", params: { nNeighbors: 1 + Math.floor(r() * 6), weights: r() < 0.5 ? "uniform" : "distance", metric: ["euclidean", "manhattan", "chebyshev"][Math.floor(r() * 3)]!, p: 2, algorithm: "brute", leafSize: 30 }, split: true, compare: ["predictions"], rows: "test" }; } },
});
