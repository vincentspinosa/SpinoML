/** multi_label_one_hot against pandas Series.str.get_dummies(sep), labels learned on training rows (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const TAGS = { id: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], tags: ["a|b", "b", null, "", "c|a", "b|b|d", "a", "e|f", "f", "d|a"] };
opSuite({
  op: "multi_label_one_hot",
  reference: "pandas Series.str.get_dummies(sep), labels learned on training rows",
  script: "preprocessing/ops3.py",
  corpus: [
    ...["|", " ", ",", "a"].flatMap((separator) => [
      { name: `edge_text, "${separator}"`, corpus: "edge_text", columns: ["text"], params: { separator, dropOriginal: true } },
      { name: `tags, "${separator}", keep the column`, data: TAGS, columns: ["tags"], params: { separator, dropOriginal: false } },
    ]),
    { name: "tags, 70/30 split (labels from training rows)", data: TAGS, columns: ["tags"], params: { separator: "|", dropOriginal: true }, split: true },
    { name: "edge_categories, _", corpus: "edge_categories", columns: ["cat"], params: { separator: "_", dropOriginal: true } },
  ],
  edge: [
    { name: "missing values and empty texts", data: { tags: [null, "a|b", "", null] }, columns: ["tags"], params: { separator: "|", dropOriginal: true } },
    { name: "the same label everywhere", data: { tags: ["a", "a", "a"] }, columns: ["tags"], params: { separator: "|", dropOriginal: true } },
    { name: "one training row", data: { tags: ["a|b"] }, columns: ["tags"], params: { separator: "|", dropOriginal: true } },
    { name: "label names collide", data: { t: ["x|y"], t_x: [1] }, columns: ["t"], params: { separator: "|", dropOriginal: false } }],
  fuzz: { seed: 61013, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 15); return { name: "", data: { t: randomTexts(r, n, { maxLen: 6 }) }, columns: ["t"], params: { separator: [",", " ", "-", "a"][Math.floor(r() * 4)]!, dropOriginal: r() < 0.5 }, split: r() < 0.3 && n >= 5 }; } },
});
