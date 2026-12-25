/** rare_group against training counts (rare and unseen → label) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, randomTexts } from "../ops.shared";

const CATS = { w: ["x", "y", "x", null, "z", "x", "y", "x", "w", "x", "y", "q"], n: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] };

opSuite({
  op: "rare_group",
  reference: "pandas value_counts on the training rows; categories below minCount, and unseen ones, → label",
  corpus: [
    ...[1, 2, 5, 20].flatMap((minCount) => [false, true].map((split) => ({ name: `edge_categories, minCount ${minCount}${split ? ", 70/30 split" : ""}`, corpus: "edge_categories", columns: ["cat"], params: { minCount, label: "Other" }, split }))),
    { name: "edge_text, minCount 2", corpus: "edge_text", columns: ["text"], params: { minCount: 2, label: "rare" } },
  ],
  edge: [
    { name: "a constant column", data: { w: ["a", "a", "a"] }, columns: ["w"], params: { minCount: 2, label: "rare" } },
    { name: "one training row", data: { w: ["a"] }, columns: ["w"], params: { minCount: 2, label: "rare" } },
    { name: "missing values stay missing; unseen → label", data: CATS, columns: ["w"], params: { minCount: 2, label: "Other" }, split: true },
    { name: "label equal to an existing category", data: CATS, columns: ["w"], params: { minCount: 3, label: "x" } },
  ],
  fuzz: { seed: 7489, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 30); return { name: "", data: { w: randomTexts(r, n, { maxLen: 1 }), n: Array.from({ length: n }, (_, i) => i) }, columns: ["w"], params: { minCount: 1 + Math.floor(r() * 4), label: "Other" }, split: r() < 0.5 && n >= 6 }; } },
});
