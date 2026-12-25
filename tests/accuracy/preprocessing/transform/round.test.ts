/** round against exact decimal rounding, halves away from zero (decimal.ROUND_HALF_UP) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData } from "../ops.shared";

opSuite({
  op: "round",
  reference: "exact decimal rounding, halves away from zero (decimal.ROUND_HALF_UP)",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [0, 2].map((decimals) => ({ name: `${corpus}, ${decimals} decimals`, corpus, columns: names.slice(0, 3), params: { decimals } }));
    }),
    { name: "reg_medium, −1 decimals (tens)", corpus: "reg_medium", columns: ["x1", "x2"], params: { decimals: -1 } },
  ],
  edge: [
    { name: "−10 decimals (the minimum)", data: { a: [123456789012, -98765432109, 4.9e9, 5e9, 1.5e10, 0] }, columns: ["a"], params: { decimals: -10 } },
    { name: "15 decimals (the maximum)", corpus: "edge_magnitudes", columns: ["tiny", "mixed"], params: { decimals: 15 } },
    { name: "15 decimals on ordinary values", corpus: "diabetes", columns: ["age", "bmi"], params: { decimals: 15 } },
    { name: "missing values stay missing", corpus: "edge_missing", columns: ["a", "b"], params: { decimals: 2 } },
    { name: "halves and binary near-halves", data: { a: [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.675, 1.005, 0.125, 0.375, 1.0049999999999999, 1e300, 5e-324, null] }, columns: ["a"], params: { decimals: 2 } },
    { name: "halves, 0 decimals", data: { a: [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 4503599627370495.5, 0.49999999999999994] }, columns: ["a"], params: { decimals: 0 } },
  ],
  fuzz: { seed: 69076, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 30); const d = Math.floor(r() * 8) - 2;
      const a = Array.from({ length: n }, () => (r() < 0.1 ? null : r() < 0.4 ? (Math.round((r() - 0.5) * 2000) + 0.5) / 10 ** Math.max(0, d) : (r() - 0.5) * 10 ** (r() * 6 - 2)));
      return { name: "", data: { a }, columns: ["a"], params: { decimals: d } }; } },
});
