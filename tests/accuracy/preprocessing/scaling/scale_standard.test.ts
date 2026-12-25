/** scale_standard against sklearn.preprocessing.StandardScaler, exact on the correctly rounded state (μ, σ population; σ = 0 → 1) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

const P = { withMean: true, withStd: true };

opSuite({
  op: "scale_standard",
  reference: "sklearn.preprocessing.StandardScaler, exact on the correctly rounded state (μ, σ population; σ = 0 → 1)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 4);
      return [false, true].map((split) => ({ name: `${corpus}${split ? ", 70/30 split" : ""}`, corpus, columns: names, params: P, split }));
    }),
  ],
  edge: [
    { name: "one training row", data: { a: [5], b: [-2] }, columns: ["a", "b"], params: P },
    { name: "constant and near-constant columns", corpus: "edge_constant", columns: ["const", "near_const", "x"], params: P },
    { name: "missing values", corpus: "edge_missing", columns: ["a", "b", "c"], params: P },
    { name: "large magnitudes", corpus: "edge_magnitudes", columns: ["tiny", "mixed"], params: P },
    { name: "without centring", corpus: "reg_small", columns: ["x1", "x2"], params: { withMean: false, withStd: true } },
    { name: "without scaling", corpus: "reg_small", columns: ["x1", "x2"], params: { withMean: true, withStd: false } },
  ],
  fuzz: { seed: 31612, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: P, split: r() < 0.5 && n >= 6 }; } },
});
