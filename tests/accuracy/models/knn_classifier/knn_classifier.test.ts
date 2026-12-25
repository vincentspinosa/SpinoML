/** knn_classifier against sklearn.neighbors.KNeighborsClassifier(algorithm='brute') on tie-free data (predictions and vote fractions) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

modelSuite({
  id: "knn_classifier",
  reference: "sklearn.neighbors.KNeighborsClassifier(algorithm='brute') on tie-free data (predictions and vote fractions)",
  corpus: [
    ...[["reg_medium", "regression"], ["clusters", "multiclass"], ["bin_medium", "binary"], ["multi_small", "multiclass"]].filter(([, t]) => t !== 'regression').flatMap(([corpus, task]) => [[5, "uniform", "minkowski", 2], [3, "distance", "manhattan", 1], [7, "uniform", "chebyshev", 2], [4, "distance", "minkowski", 3], [6, "uniform", "cosine", 2]].map(([nNeighbors, weights, metric, p], k) => ({ name: `${corpus}, k ${nNeighbors}, ${weights}, ${metric}${metric === "minkowski" ? " p " + p : ""}`, corpus: corpus!, task: task as never, params: { nNeighbors, weights, metric, p, algorithm: "brute", leafSize: 30 }, split: k % 2 === 0, compare: ["predictions" as const, "proba" as const], rows: "test" as const }))),
  ],
  edge: [
    { name: "vote tie → smallest class", data: { a: [0, 1, 2, 3, 10], y: ["b", "a", "b", "a", "a"] }, task: "binary", params: { nNeighbors: 4, weights: "uniform", metric: "euclidean", p: 2, algorithm: "brute", leafSize: 30 }, compare: ["predictions", "proba"] },
  ],
  fuzz: { seed: 84168, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0 }) as number[], y: a.map((v, i) => (i % 3 === 0 ? "p" : i % 3 === 1 ? "q" : v + r() > 0 ? "p" : "q")) }, task: "binary", params: { nNeighbors: 1 + 2 * Math.floor(r() * 3), weights: r() < 0.5 ? "uniform" : "distance", metric: ["euclidean", "manhattan"][Math.floor(r() * 2)]!, p: 2, algorithm: "brute", leafSize: 30 }, split: true, compare: ["predictions", "proba"], rows: "test" }; } },
});
