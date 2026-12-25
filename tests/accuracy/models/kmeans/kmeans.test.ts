/** kmeans against sklearn.cluster.KMeans(algorithm='lloyd', k-means++, n_init ≥ 10) on well-separated clusters: the same partition (labels renumbered by first appearance) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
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
  id: "kmeans",
  reference: "sklearn.cluster.KMeans(algorithm='lloyd', k-means++, n_init ≥ 10) on well-separated clusters: the same partition (labels renumbered by first appearance)",
  corpus: [
    ...[2, 3, 4, 5, 6].flatMap((k) => [false, true].map((split) => ({ name: `${k} blobs${split ? ", fitted on 70 %, predicted on all" : ""}`, data: blobs(100 + k, k, 40), task: "clustering" as const, params: { nClusters: k, init: "k-means++", nInit: 10, maxIter: 300, tol: 1e-4, seed: "1" }, split, compare: ["labels" as const] }))),
    { name: "clusters corpus, k 4", corpus: "clusters", task: "clustering", params: { nClusters: 4, init: "k-means++", nInit: 10, maxIter: 300, tol: 1e-4, seed: "1" }, compare: ["labels"] },
    { name: "clusters corpus, k 4, random init", corpus: "clusters", task: "clustering", params: { nClusters: 4, init: "random", nInit: 10, maxIter: 300, tol: 1e-4, seed: "1" }, compare: ["labels"] },
  ],
  edge: [
    { name: "extreme magnitudes (1e100)", data: { a: [1e100, 2e100, 3e100, 10e100, 11e100, 12e100], b: [1e100, 1.5e100, 1e100, 10e100, 10.5e100, 11e100] }, task: "clustering", params: { nClusters: 2, init: "k-means++", nInit: 10, maxIter: 300, tol: 1e-4, seed: "1" }, compare: ["labels"] },
    { name: "a constant feature", data: { c: [1, 1, 1, 1, 1, 1], x: [0, 0.2, 0.4, 5, 5.2, 5.4] }, task: "clustering", params: { nClusters: 2, init: "k-means++", nInit: 10, maxIter: 300, tol: 1e-4, seed: "1" }, compare: ["labels"] },
    { name: "one cluster", data: blobs(7, 1, 30), task: "clustering", params: { nClusters: 1, init: "k-means++", nInit: 10, maxIter: 300, tol: 1e-4, seed: "1" }, compare: ["labels"] },
  ],
  fuzz: { seed: 72495, count: 30, make: (r) => { const k = 2 + Math.floor(r() * 4); return { name: "", data: blobs(Math.floor(r() * 1e6), k, 10 + Math.floor(r() * 30)), task: "clustering", params: { nClusters: k, init: "k-means++", nInit: 10, maxIter: 300, tol: 1e-4, seed: "2" }, compare: ["labels"] }; } },
});
