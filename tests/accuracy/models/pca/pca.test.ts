/** pca against sklearn.decomposition.PCA(svd_solver='full') (scikit-learn's sign convention), optionally after StandardScaler (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

modelSuite({
  id: "pca",
  reference: "sklearn.decomposition.PCA(svd_solver='full') (scikit-learn's sign convention), optionally after StandardScaler",
  tol: 1e-8,
  corpus: [
    ...["reg_medium", "diabetes", "wine", "clusters", "breast_cancer"].flatMap((corpus) => [["all", false, false], ["integer", true, false], ["variance_fraction", false, true], ["mle", false, false]].map(([nComponents, standardize, whiten], k) => ({ name: `${corpus}, ${nComponents}${standardize ? ", standardized" : ""}${whiten ? ", whitened" : ""}${k === 1 ? ", 70/30 split" : ""}`, corpus, task: "decomposition" as const, features: Object.keys(corpusTable(corpus)).slice(0, 6), params: { nComponents, k: 3, fraction: 0.9, standardize, whiten }, split: k === 1, compare: ["components" as const] }))),
  ],
  edge: [
    { name: "a constant feature (a zero-variance component)", corpus: "edge_constant", task: "decomposition", features: ["const", "x", "y"], params: { nComponents: "integer", k: 2, fraction: 0.9, standardize: false, whiten: false }, compare: ["components"] },
    { name: "extreme magnitudes (1e100)", data: { a: [1e100, 2e100, 3e100, 10e100, 11e100, 12e100], b: [1e100, 1.5e100, 1e100, 10e100, 10.5e100, 11e100] }, task: "decomposition", params: { nComponents: "all", k: 1, fraction: 0.9, standardize: false, whiten: false }, compare: ["components"], tol: 1e-6 },
    { name: "one feature", corpus: "reg_small", task: "decomposition", features: ["x1"], params: { nComponents: "all", k: 1, fraction: 0.9, standardize: false, whiten: false }, compare: ["components"] },
  ],
  fuzz: { seed: 83864, count: 30, make: (r) => { const n = 8 + Math.floor(r() * 30); const a = randomNumbers(r, n, { missing: 0, scale: 3 }) as number[]; return { name: "", data: { a, b: a.map((v) => v * 0.5 + r()), c: randomNumbers(r, n, { missing: 0, scale: 1 }) as number[] }, task: "decomposition", params: { nComponents: r() < 0.5 ? "all" : "integer", k: 2, fraction: 0.9, standardize: r() < 0.5, whiten: r() < 0.3 }, split: r() < 0.3, compare: ["components"] }; } },
});
