/** impute_knn against KNNImputer(metric='nan_euclidean') exactly on the training rows (exact distances; exact ties → lower row index; scikit-learn breaks near-ties by float rounding) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "impute_knn",
  reference: "KNNImputer(metric='nan_euclidean') exactly on the training rows (exact distances; exact ties → lower row index; scikit-learn breaks near-ties by float rounding)",
  script: "preprocessing/ops2.py",
  tol: 1e-10,
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const d = corpusData(corpus); const names = Object.keys(d).slice(0, 3);
      const data = Object.fromEntries(Object.entries(d).map(([k, v]) => [k, names.includes(k) ? v.map((x, i) => ((i * 7 + k.length) % 9 === 0 ? null : x)) : v]));
      return [false, true].map((split) => ({ name: `${corpus} with holes${split ? ", 70/30 split" : ""}`, data, columns: names, params: { k: [1, 3, 5][corpus.length % 3]!, weights: split ? "distance" : "uniform" }, split }));
    }),
  ],
  edge: [
    { name: "a constant column", data: { c: [2, 2, 2, 2, 2], x: [1, null, 3, 4, null] }, columns: ["c", "x"], params: { k: 2, weights: "uniform" } },
    { name: "one training row", data: { a: [1], b: [2] }, columns: ["a", "b"], params: { k: 2, weights: "uniform" } },
    { name: "tied distances (lower row index first)", data: { a: [0, 1, -1, 0, 2], b: [10, 20, 30, null, 40] }, columns: ["a", "b"], params: { k: 1, weights: "uniform" } },
    { name: "no donor → training mean", corpus: "edge_missing", columns: ["a", "b", "c"], params: { k: 2, weights: "uniform" } },
    { name: "k larger than the donors", data: { a: [1, 2, null, 4], b: [1, null, 3, 4] }, columns: ["a", "b"], params: { k: 10, weights: "distance" } },
  ],
  fuzz: { seed: 18986, count: 80, make: (r) => { const n = 4 + Math.floor(r() * 25); const g = () => Array.from({ length: n }, () => (r() < 0.2 ? null : (r() - 0.5) * 10)); return { name: "", data: { a: g(), b: g(), c: g() }, columns: ["a", "b", "c"], params: { k: 1 + Math.floor(r() * 4), weights: r() < 0.5 ? "uniform" : "distance" }, split: r() < 0.3 }; } },
});
