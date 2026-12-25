/** frequency_encode against pandas value_counts on the training rows (unseen → 0) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, randomTexts } from "../ops.shared";

const CATS = { w: ["x", "y", "x", null, "z", "x", "y", "x", "w", "x", "y", "q"], n: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] };

opSuite({
  op: "frequency_encode",
  reference: "pandas.Series.value_counts(normalize) on the training rows, missing excluded; unseen categories → 0",
  corpus: [
    ...["frequency", "count"].flatMap((output) => [false, true].flatMap((split) => [
      { name: `edge_categories, ${output}${split ? ", 70/30 split" : ""}`, corpus: "edge_categories", columns: ["cat"], params: { output }, split },
      { name: `edge_text, ${output}${split ? ", 70/30 split" : ""}`, corpus: "edge_text", columns: ["text"], params: { output }, split },
    ])),
  ],
  edge: [
    { name: "a constant column", data: { w: ["a", "a", "a"] }, columns: ["w"], params: { output: "frequency" } },
    { name: "one training row", data: { w: ["a"] }, columns: ["w"], params: { output: "count" } },
    { name: "tied frequencies", data: { w: ["a", "b", "a", "b", "c", "c"] }, columns: ["w"], params: { output: "frequency" } },
    { name: "missing values excluded from the denominator", data: CATS, columns: ["w"], params: { output: "frequency" } },
    { name: "unseen test categories → 0", data: CATS, columns: ["w"], params: { output: "count" }, split: true },
    { name: "single category", data: { w: ["a", "a", "a"] }, columns: ["w"], params: { output: "frequency" } },
  ],
  fuzz: { seed: 7369, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 30); return { name: "", data: { w: randomTexts(r, n, { maxLen: 1 }), n: Array.from({ length: n }, (_, i) => i) }, columns: ["w"], params: { output: r() < 0.5 ? "frequency" : "count" }, split: r() < 0.5 && n >= 6 }; } },
});
