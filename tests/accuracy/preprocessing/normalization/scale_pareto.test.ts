/** scale_pareto against exact Pareto scaling (x − μ) / √σ, population σ (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "scale_pareto",
  reference: "(x − μ) / √σ with the training mean and population standard deviation (fractions, 80-digit decimal roots)",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [false, true].map((split) => ({ name: `${corpus}${split ? ", 70/30 split" : ""}`, corpus, columns: names.slice(0, 4), params: {}, split }));
    }),
  ],
  edge: [
    { name: "one training row", data: { a: [5], b: [-2] }, columns: ["a", "b"], params: {} },
    { name: "constant and near-constant columns", corpus: "edge_constant", columns: ["const", "near_const", "x"], params: {} },
    { name: "missing values", corpus: "edge_missing", columns: ["a", "b", "c"], params: {} },
    { name: "large magnitudes", corpus: "edge_magnitudes", columns: ["tiny", "mixed"], params: {} },
  ],
  fuzz: { seed: 7243, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: {}, split: r() < 0.5 && n >= 6 }; } },
});
