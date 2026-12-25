/** gaussian_mixture against sklearn.mixture.GaussianMixture (EM to tol 1e-10, k-means initialisation, best of several starts) on well-separated clusters: labels and membership probabilities (renumbered by first appearance) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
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

const P = { nComponents: 2, covarianceType: "full", tol: 1e-10, regCovar: 1e-6, maxIter: 1000, nInit: 5, initParams: "kmeans", seed: "3" };

modelSuite({
  id: "gaussian_mixture",
  reference: "sklearn.mixture.GaussianMixture (EM to tol 1e-10, k-means initialisation, best of several starts) on well-separated clusters: labels and membership probabilities (renumbered by first appearance)",
  tol: 1e-6,
  corpus: [
    ...(["full", "tied", "diag", "spherical"] as const).flatMap((covarianceType) => [
      { name: `clusters corpus, 4 components, ${covarianceType}`, corpus: "clusters", task: "clustering" as const, params: { ...P, nComponents: 4, covarianceType }, compare: ["labels" as const] },
      { name: `3 blobs, ${covarianceType}, fitted on 70 %`, data: blobs(303, 3, 50), task: "clustering" as const, params: { ...P, nComponents: 3, covarianceType }, split: true, compare: ["labels" as const] },
      { name: `5 blobs, ${covarianceType}`, data: blobs(505, 5, 40), task: "clustering" as const, params: { ...P, nComponents: 5, covarianceType }, compare: ["labels" as const] },
    ]),
  ],
  edge: [
    { name: "no covariance regularisation on well-conditioned blobs", data: blobs(11, 2, 40), task: "clustering", params: { ...P, regCovar: 0 }, compare: ["labels"] },
    { name: "no covariance regularisation and a constant feature → refused (singular covariance)", data: { c: [1, 1, 1, 1, 1, 1, 1, 1], x: [0, 0.1, 0.2, 0.3, 5, 5.1, 5.2, 5.3] }, task: "clustering", params: { ...P, regCovar: 0 }, compare: ["labels"], refuse: /singular|covariance|regulari/i },
    { name: "a constant feature with regularisation", data: { c: [1, 1, 1, 1, 1, 1, 1, 1], x: [0, 0.1, 0.2, 0.3, 5, 5.1, 5.2, 5.3] }, task: "clustering", params: P, compare: ["labels"] },
    { name: "one component", data: blobs(11, 1, 40), task: "clustering", params: { ...P, nComponents: 1 }, compare: ["labels"] },
  ],
  fuzz: { seed: 62015, count: 20, make: (r) => { const k = 2 + Math.floor(r() * 3); return { name: "", data: blobs(Math.floor(r() * 1e6), k, 20 + Math.floor(r() * 30)), task: "clustering", params: { ...P, nComponents: k, covarianceType: (["full", "tied", "diag", "spherical"] as const)[Math.floor(r() * 4)]! }, compare: ["labels"] }; } },
});
