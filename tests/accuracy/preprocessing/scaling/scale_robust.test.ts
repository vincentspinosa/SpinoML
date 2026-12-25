/** scale_robust against sklearn.preprocessing.RobustScaler, exact type-7 quantiles on the correctly rounded state (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

const P = { withCentering: true, withScaling: true, quantileLow: 25, quantileHigh: 75 };

opSuite({
  op: "scale_robust",
  reference: "sklearn.preprocessing.RobustScaler, exact type-7 quantiles on the correctly rounded state",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 4);
      return [false, true].map((split) => ({ name: `${corpus}${split ? ", 70/30 split" : ""}`, corpus, columns: names, params: P, split }));
    }),
  ],
  edge: [
    { name: "centring only (no scaling)", corpus: "diabetes", columns: ["age", "bmi"], params: { ...P, withScaling: false } },
    { name: "quantile range 0–100 (minimum to maximum)", corpus: "diabetes", columns: ["age", "bmi"], params: { ...P, quantileLow: 0, quantileHigh: 100 } },
    { name: "quantile low 100, high 100 → refused (low must be below high)", corpus: "diabetes", columns: ["age"], params: { ...P, quantileLow: 100, quantileHigh: 100 }, refuse: /quantile/i },
    { name: "quantile low 50, high 0 → refused (low must be below high)", corpus: "diabetes", columns: ["age"], params: { ...P, quantileLow: 50, quantileHigh: 0 }, refuse: /quantile/i },
    { name: "one training row", data: { a: [5], b: [-1] }, columns: ["a", "b"], params: P },
    { name: "tied values on the quartiles", corpus: "edge_ties", columns: ["x", "score"], params: P },
    { name: "constant and near-constant columns", corpus: "edge_constant", columns: ["const", "near_const", "x"], params: P },
    { name: "missing values", corpus: "edge_missing", columns: ["a", "b", "c"], params: P },
    { name: "large magnitudes", corpus: "edge_magnitudes", columns: ["tiny", "mixed"], params: P },
    { name: "10–90 range, no centring", corpus: "diabetes", columns: ["age", "bmi"], params: { withCentering: false, withScaling: true, quantileLow: 10, quantileHigh: 90 } },
    { name: "quantile levels 33.3 / 66.7", corpus: "iris", columns: ["sepal_length_cm"], params: { withCentering: true, withScaling: true, quantileLow: 33.3, quantileHigh: 66.7 } },
  ],
  fuzz: { seed: 52728, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: P, split: r() < 0.5 && n >= 6 }; } },
});
