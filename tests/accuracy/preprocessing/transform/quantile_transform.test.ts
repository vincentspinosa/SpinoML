/** quantile_transform against QuantileTransformer exactly: type-7 quantiles at levels i / (nq − 1), nq = min(n, rows), forward / backward interpolation averaged (scikit-learn's percentile levels carry rounding noise: documented divergence) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "quantile_transform",
  reference: "QuantileTransformer exactly: type-7 quantiles at levels i / (nq − 1), nq = min(n, rows), forward / backward interpolation averaged (scikit-learn's percentile levels carry rounding noise: documented divergence)",
  script: "preprocessing/ops2.py",
  tol: 1e-10,
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 4);
      return [false, true].map((split) => ({ name: `${corpus}${split ? ", 70/30 split" : ""}`, corpus, columns: names, params: { output: "uniform", nQuantiles: 1000 }, split }));
    }),
    ...["diabetes", "wine"].map((corpus) => ({ name: `${corpus}, normal, 50 quantiles`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 3), params: { output: "normal", nQuantiles: 50 } })),
  ],
  edge: [
    { name: "a constant column", corpus: "edge_constant", columns: ["const"], params: { output: "uniform", nQuantiles: 1000 } },
    { name: "one training row → refused (at least 2 values)", data: { a: [3] }, columns: ["a"], params: { output: "uniform", nQuantiles: 1000 }, refuse: /at least 2/i },
    { name: "ties", corpus: "edge_ties", columns: ["x", "score"], params: { output: "uniform", nQuantiles: 1000 } },
    { name: "missing values", corpus: "edge_missing", columns: ["a", "b"], params: { output: "normal", nQuantiles: 10 } },
    { name: "values beyond the training range", data: { a: [1, 2, 3, 4, 5, 6, 7, 8, 9, 100] }, columns: ["a"], params: { output: "normal", nQuantiles: 5 }, split: true },
  ],
  fuzz: { seed: 44022, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { output: r() < 0.5 ? "uniform" : "normal", nQuantiles: 2 + Math.floor(r() * 30) }, split: r() < 0.5 && n >= 6 }; } },
});
