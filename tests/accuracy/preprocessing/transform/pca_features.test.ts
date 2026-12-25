/** pca_features against sklearn.decomposition.PCA(svd_solver='full') on the training rows (scikit-learn's sign convention) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "pca_features",
  reference: "sklearn.decomposition.PCA(svd_solver='full') on the training rows (scikit-learn's sign convention)",
  script: "preprocessing/ops2.py",
  tol: 1e-9,
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 4);
      return [
        { name: `${corpus}, 2 components`, corpus, columns: names, params: { mode: "integer", k: 2, fraction: 0.95, whiten: false, keepOriginal: false, prefix: "PC" } },
        { name: `${corpus}, 90 % of the variance, whitened, 70/30 split`, corpus, columns: names, params: { mode: "variance_fraction", k: 2, fraction: 0.9, whiten: true, keepOriginal: true, prefix: "C" }, split: true },
      ];
    }),
  ],
  edge: [
    { name: "missing cells → missing scores", corpus: "edge_missing", columns: ["a", "b", "c"], params: { mode: "integer", k: 2, fraction: 0.95, whiten: false, keepOriginal: true, prefix: "PC" } },
    { name: "rank-deficient columns (a, b, a + b), first component (the second's sign is set by rounding: tied loadings)", corpus: "edge_collinear", columns: ["a", "b", "a_plus_b"], params: { mode: "integer", k: 1, fraction: 0.95, whiten: false, keepOriginal: false, prefix: "PC" } },
  ],
  fuzz: { seed: 17265, count: 60, make: (r) => { const n = 6 + Math.floor(r() * 30); const a = randomNumbers(r, n, { missing: 0, scale: 3 }) as number[]; return { name: "", data: { a, b: a.map((v) => v * (r() - 0.5) + r()), c: randomNumbers(r, n, { missing: 0, scale: 1 }) }, columns: ["a", "b", "c"], params: { mode: "integer", k: 1 + Math.floor(r() * 2), fraction: 0.95, whiten: r() < 0.3, keepOriginal: false, prefix: "PC" }, split: r() < 0.3 }; } },
});
