/** binning against sklearn.preprocessing.KBinsDiscretizer for uniform; quantile exact (levels e / n, repeated edges removed: documented divergence); explicit edges compared exactly, outer bins open-ended (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "binning",
  reference: "sklearn.preprocessing.KBinsDiscretizer for uniform; quantile exact (levels e / n, repeated edges removed: documented divergence); explicit edges compared exactly, outer bins open-ended",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => [["uniform", 4, "ordinal"], ["quantile", 5, "ordinal"], ["quantile", 3, "onehot"]].map(([strategy, nBins, output], k) => ({ name: `${corpus}, ${strategy} ${nBins}, ${output}${k === 1 ? ", 70/30 split" : ""}`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 2), params: { strategy, nBins, edges: [], output }, split: k === 1 }))),
  ],
  edge: [
    { name: "1000 bins (the maximum), uniform", corpus: "diabetes", columns: ["bmi"], params: { strategy: "uniform", nBins: 1000, edges: [], output: "ordinal" } },
    { name: "missing values stay missing", corpus: "edge_missing", columns: ["a", "b"], params: { strategy: "quantile", nBins: 3, edges: [], output: "ordinal" } },
    { name: "one training row", data: { a: [4] }, columns: ["a"], params: { strategy: "uniform", nBins: 3, edges: [], output: "ordinal" } },
    { name: "explicit edges", corpus: "reg_small", columns: ["x1"], params: { strategy: "explicit", nBins: 5, edges: [-1, 0, 0.5, 1], output: "ordinal" } },
    { name: "values on and just below the edges", data: { a: [0, 1, 1.99999, 2, 3, 3.9999999, 4, 5, 6] }, columns: ["a"], params: { strategy: "explicit", nBins: 5, edges: [0, 2, 4, 6], output: "onehot" } },
    { name: "ties merge quantile edges", corpus: "edge_ties", columns: ["x"], params: { strategy: "quantile", nBins: 10, edges: [], output: "ordinal" } },
    { name: "constant column → one bin", corpus: "edge_constant", columns: ["const"], params: { strategy: "uniform", nBins: 4, edges: [], output: "ordinal" } },
  ],
  fuzz: { seed: 49025, count: 150, make: (r) => { const n = 4 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { strategy: r() < 0.5 ? "uniform" : "quantile", nBins: 2 + Math.floor(r() * 6), edges: [], output: r() < 0.7 ? "ordinal" : "onehot" }, split: r() < 0.5 && n >= 6 }; } },
});
