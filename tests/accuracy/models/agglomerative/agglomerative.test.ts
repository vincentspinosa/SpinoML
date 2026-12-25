/** agglomerative against sklearn.cluster.AgglomerativeClustering (labels renumbered by first appearance; tie-free data) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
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
  id: "agglomerative",
  reference: "sklearn.cluster.AgglomerativeClustering (labels renumbered by first appearance; tie-free data)",
  corpus: [
    ...[["ward", "euclidean"], ["complete", "euclidean"], ["average", "manhattan"], ["single", "euclidean"], ["average", "cosine"], ["complete", "manhattan"]].flatMap(([linkage, metric]) => [
      { name: `reg_small, ${linkage}, ${metric}, 3 clusters`, corpus: "reg_small", task: "clustering" as const, features: ["x1", "x2", "x3", "x4"], params: { nClusters: 3, linkage, metric, cophenetic: false, distanceThreshold: null, connectivity: "none", nNeighbors: 10 }, compare: ["labels" as const] },
      { name: `clusters corpus, ${linkage}, ${metric}, 4 clusters`, corpus: "clusters", task: "clustering" as const, params: { nClusters: 4, linkage, metric, cophenetic: false, distanceThreshold: null, connectivity: "none", nNeighbors: 10 }, compare: ["labels" as const] },
    ]),
  ],
  edge: [
    { name: "distance threshold 0: every distinct row its own cluster", data: { a: [0, 1, 3, 7], b: [0, 0, 1, 1] }, task: "clustering", params: { nClusters: null, linkage: "single", metric: "euclidean", cophenetic: false, distanceThreshold: 0, connectivity: "none", nNeighbors: 10 }, compare: ["labels"] },
    { name: "extreme magnitudes (1e100)", data: { a: [1e100, 2e100, 3e100, 10e100, 11e100, 12e100], b: [1e100, 1.5e100, 1e100, 10e100, 10.5e100, 11e100] }, task: "clustering", params: { nClusters: 2, linkage: "ward", metric: "euclidean", cophenetic: false, distanceThreshold: null, connectivity: "none", nNeighbors: 10 }, compare: ["labels"] },
    { name: "a constant feature", data: { c: [1, 1, 1, 1, 1, 1], x: [0, 0.2, 0.4, 5, 5.2, 5.4] }, task: "clustering", params: { nClusters: 2, linkage: "ward", metric: "euclidean", cophenetic: false, distanceThreshold: null, connectivity: "none", nNeighbors: 10 }, compare: ["labels"] },
    { name: "tied merge distances (single linkage)", data: { a: [0, 1, 2, 3, 10, 11], b: [0, 0, 0, 0, 0, 0] }, task: "clustering", params: { nClusters: 2, linkage: "single", metric: "euclidean", cophenetic: false, distanceThreshold: null, connectivity: "none", nNeighbors: 10 }, compare: ["labels"] },
    { name: "distance threshold", corpus: "clusters", task: "clustering", params: { nClusters: null, linkage: "ward", metric: "euclidean", cophenetic: false, distanceThreshold: 30, connectivity: "none", nNeighbors: 10 }, compare: ["labels"] },
    { name: "every row its own cluster", data: { a: [0, 1, 3], b: [0, 0, 0] }, task: "clustering", params: { nClusters: 3, linkage: "single", metric: "euclidean", cophenetic: false, distanceThreshold: null, connectivity: "none", nNeighbors: 10 }, compare: ["labels"] },
  ],
  fuzz: { seed: 81794, count: 40, make: (r) => ({ name: "", data: blobs(Math.floor(r() * 1e6), 2 + Math.floor(r() * 4), 5 + Math.floor(r() * 20)), task: "clustering", params: { nClusters: 2 + Math.floor(r() * 4), linkage: ["ward", "complete", "average", "single"][Math.floor(r() * 4)]!, metric: "euclidean", cophenetic: false, distanceThreshold: null, connectivity: "none", nNeighbors: 10 }, compare: ["labels"] }) },
});
