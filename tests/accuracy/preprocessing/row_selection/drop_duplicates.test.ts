/** drop_duplicates against pandas.DataFrame.drop_duplicates(subset, keep) on the training rows (validation / test rows kept) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "drop_duplicates",
  reference: "pandas.DataFrame.drop_duplicates(subset, keep) on the training rows (validation / test rows kept)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["first", "last", "none"].flatMap((keep) => [
      { name: `edge_duplicates on a, b, keep ${keep}`, corpus: "edge_duplicates", columns: ["a", "b"], params: { keep } },
      { name: `iris on the measurements, keep ${keep}, 70/30 split`, corpus: "iris", columns: ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"], params: { keep }, split: true },
      { name: `edge_categories on cat, keep ${keep}`, corpus: "edge_categories", columns: ["cat"], params: { keep } },
    ]),
  ],
  edge: [
    { name: "missing values are equal to each other", data: { a: [1, null, 1, null, 2], b: ["x", "y", "x", "y", null] }, columns: ["a", "b"], params: { keep: "first" } },
    { name: "test rows untouched (split)", data: { a: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1] }, columns: ["a"], params: { keep: "first" }, split: true },
  ],
  fuzz: { seed: 16178, count: 120, make: (r) => { const n = 2 + Math.floor(r() * 30); return { name: "", data: { a: Array.from({ length: n }, () => (r() < 0.1 ? null : Math.floor(r() * 4))), b: randomTexts(r, n, { maxLen: 1 }) }, columns: r() < 0.5 ? ["a"] : ["a", "b"], params: { keep: ["first", "last", "none"][Math.floor(r() * 3)]! }, split: r() < 0.4 && n >= 6 }; } },
});
