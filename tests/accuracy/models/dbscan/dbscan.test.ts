/** dbscan against sklearn.cluster.DBSCAN (labels renumbered by first appearance; noise −1) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";
import { seeded } from "../../datasets";

/** k well-separated Gaussian blobs in 2-D (seeded): centres 10 apart, spread 1 (plus optional uniform noise rows). */
function blobs(seed: number, k: number, perBlob: number, noise = 0): Record<string, number[]> {
  const r = seeded(seed);
  const g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const a: number[] = [], b: number[] = [];
  for (let c = 0; c < k; c++) for (let i = 0; i < perBlob; i++) { a.push(10 * Math.cos((2 * Math.PI * c) / k) + g()); b.push(10 * Math.sin((2 * Math.PI * c) / k) + g()); }
  for (let i = 0; i < noise; i++) { a.push(30 * r() - 15); b.push(30 * r() - 15); }
  return { a, b };
}

modelSuite({
  id: "dbscan",
  reference: "sklearn.cluster.DBSCAN (labels renumbered by first appearance; noise −1)",
  corpus: [
    ...[[1, 5, "euclidean"], [1.5, 5, "euclidean"], [1.5, 10, "manhattan"], [1, 3, "minkowski"]].flatMap(([eps, minSamples, metric]) => [
      { name: `clusters corpus, ε ${eps}, ${minSamples} samples, ${metric}`, corpus: "clusters", task: "clustering" as const, params: { eps, minSamples, metric, p: 3 }, compare: ["labels" as const] },
      { name: `4 blobs with noise rows, ε ${eps}, ${minSamples} samples, ${metric}`, data: blobs(41, 4, 40, 30), task: "clustering" as const, params: { eps, minSamples, metric, p: 3 }, compare: ["labels" as const] },
    ]),
    { name: "anomaly corpus, ε 2", corpus: "anomaly", task: "clustering", params: { eps: 2, minSamples: 5, metric: "euclidean", p: 2 }, compare: ["labels"] },
    { name: "reg_small, ε 1.5", corpus: "reg_small", task: "clustering", features: ["x1", "x2", "x3", "x4"], params: { eps: 1.5, minSamples: 3, metric: "euclidean", p: 2 }, compare: ["labels"] },
  ],
  edge: [
    { name: "Minkowski p = 1 (the minimum)", corpus: "clusters", task: "clustering", params: { eps: 1.5, minSamples: 5, metric: "minkowski", p: 1 }, compare: ["labels"] },
    { name: "extreme magnitudes (1e100)", data: { a: [1e100, 2e100, 3e100, 10e100, 11e100, 12e100], b: [1e100, 1.5e100, 1e100, 10e100, 10.5e100, 11e100] }, task: "clustering", params: { eps: 3e100, minSamples: 2, metric: "euclidean", p: 2 }, compare: ["labels"] },
    { name: "a constant feature", data: { c: [1, 1, 1, 1, 1, 1], x: [0, 0.2, 0.4, 5, 5.2, 5.4] }, task: "clustering", params: { eps: 0.5, minSamples: 2, metric: "euclidean", p: 2 }, compare: ["labels"] },
    { name: "tied distances", data: { a: [0, 1, 2, 3, 4, 5], b: [0, 0, 0, 0, 0, 0] }, task: "clustering", params: { eps: 1, minSamples: 3, metric: "euclidean", p: 2 }, compare: ["labels"] },
    { name: "one row", data: { a: [1], b: [2] }, task: "clustering", params: { eps: 0.5, minSamples: 1, metric: "euclidean", p: 2 }, compare: ["labels"] },
    { name: "everything noise", data: { a: [0, 10, 20, 30], b: [0, 0, 0, 0] }, task: "clustering", params: { eps: 1, minSamples: 2, metric: "euclidean", p: 2 }, compare: ["labels"] },
    { name: "one cluster (minSamples 1)", data: { a: [0, 0.5, 1, 1.5], b: [0, 0, 0, 0] }, task: "clustering", params: { eps: 0.6, minSamples: 1, metric: "euclidean", p: 2 }, compare: ["labels"] },
  ],
  fuzz: { seed: 88704, count: 40, make: (r) => ({ name: "", data: blobs(Math.floor(r() * 1e6), 2 + Math.floor(r() * 4), 10 + Math.floor(r() * 30), Math.floor(r() * 20)), task: "clustering", params: { eps: 0.8 + r(), minSamples: 2 + Math.floor(r() * 6), metric: "euclidean", p: 2 }, compare: ["labels"] }) },
});
