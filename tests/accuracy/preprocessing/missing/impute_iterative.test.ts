/** impute_iterative against sklearn.impute.IterativeImputer(estimator=Ridge(alpha), max_iter, imputation_order, initial_strategy='mean', tol=0) fitted on the training rows (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "impute_iterative",
  reference: "sklearn.impute.IterativeImputer(estimator=Ridge(alpha), max_iter, imputation_order, initial_strategy='mean', tol=0) fitted on the training rows",
  script: "preprocessing/ops2.py",
  tol: 1e-8,
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const d = corpusData(corpus); const names = Object.keys(d).slice(0, 3);
      const data = Object.fromEntries(Object.entries(d).map(([k, v]) => [k, names.includes(k) ? v.map((x, i) => ((i * 7 + k.length) % 9 === 0 ? null : x)) : v]));
      return [false, true].map((split) => ({ name: `${corpus} with holes${split ? ", 70/30 split" : ""}`, data, columns: names, params: { maxIter: [1, 5, 10][corpus.length % 3]!, alpha: [1, 0.1][corpus.length % 2]!, order: ["ascending", "descending", "roman"][corpus.length % 3]! }, split }));
    }),
  ],
  edge: [
    { name: "alpha 0 (ordinary least squares)", corpus: "edge_missing", columns: ["a", "b", "c"], params: { maxIter: 5, alpha: 0, order: "ascending" } },
    { name: "a constant column", data: { c: [2, 2, null, 2, 2, 2], x: [1, 2, 3, null, 5, 6] }, columns: ["c", "x"], params: { maxIter: 5, alpha: 1, order: "ascending" } },
    { name: "one training row", data: { a: [1], b: [2] }, columns: ["a", "b"], params: { maxIter: 5, alpha: 1, order: "ascending" } },
    { name: "extreme magnitudes", data: { a: [1e150, 2e150, null, 4e150, 5e150], b: [1e-150, null, 3e-150, 4e-150, 5e-150] }, columns: ["a", "b"], params: { maxIter: 5, alpha: 1, order: "ascending" } },
    { name: "one round", corpus: "edge_missing", columns: ["a", "b", "c"], params: { maxIter: 1, alpha: 1, order: "roman" } },
    { name: "strong ridge", corpus: "edge_missing", columns: ["a", "b"], params: { maxIter: 20, alpha: 100, order: "ascending" } },
  ],
  fuzz: { seed: 19190, count: 40, make: (r) => { const n = 8 + Math.floor(r() * 25); const a = Array.from({ length: n }, () => (r() - 0.5) * 4); const g = (s: number) => a.map((v) => (r() < 0.15 ? null : v * s + (r() - 0.5))); return { name: "", data: { a: a.map((v) => (r() < 0.15 ? null : v)), b: g(2), c: g(-1) }, columns: ["a", "b", "c"], params: { maxIter: 1 + Math.floor(r() * 10), alpha: [0.1, 1, 10][Math.floor(r() * 3)]!, order: ["ascending", "descending", "roman"][Math.floor(r() * 3)]! } }; } },
});
