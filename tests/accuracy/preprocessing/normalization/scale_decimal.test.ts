/** scale_decimal against exact decimal scaling (fractions): x / 10^j, j smallest with max|x| / 10^j < 1 (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "scale_decimal",
  reference: "exact rational x / 10^j, j smallest with max|x|_train < 10^j",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [false, true].map((split) => ({ name: `${corpus}${split ? ", 70/30 split" : ""}`, corpus, columns: names.slice(0, 4), params: {}, split }));
    }),
  ],
  edge: [
    { name: "a constant column", corpus: "edge_constant", columns: ["const", "near_const"], params: {} },
    { name: "one training row", data: { a: [512], b: [-0.03] }, columns: ["a", "b"], params: {} },
    { name: "magnitudes 1e300 … subnormal", corpus: "edge_magnitudes", columns: ["huge", "tiny", "subnormal", "mixed"], params: {} },
    { name: "max exactly a power of ten (100, 0.1, 1)", data: { a: [100, -3, 5], b: [0.1, 0.05, -0.02], c: [1, 0.5, -1] }, columns: ["a", "b", "c"], params: {} },
    { name: "all-zero column unchanged", data: { a: [0, 0, 0, null] }, columns: ["a"], params: {} },
    { name: "missing values", corpus: "edge_missing", columns: ["a", "b", "c"], params: {} },
  ],
  fuzz: { seed: 7121, count: 150, make: (r) => { const n = 4 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: {}, split: r() < 0.5 && n >= 6 }; } },
});
