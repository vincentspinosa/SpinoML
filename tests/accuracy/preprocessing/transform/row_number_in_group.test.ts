/** row_number_in_group against pandas groupby(g, dropna=False).cumcount() (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

opSuite({
  op: "row_number_in_group",
  reference: "pandas groupby(g, dropna=False).cumcount()",
  script: "preprocessing/ops3.py",
  corpus: [
    ...[["iris", "target"], ["edge_categories", "cat"], ["edge_duplicates", "y"], ["wine", "target"], ["edge_ties", "y"]].flatMap(([corpus, g]) => [
      { name: `${corpus} by ${g}`, corpus: corpus!, columns: [], params: { name: "row_in_group", start: 0, groupBy: g } },
      { name: `${corpus} by ${g}, from 1`, corpus: corpus!, columns: [], params: { name: "n", start: 1, groupBy: g } },
    ]),
  ],
  edge: [
    { name: "no group: the row position", data: { a: [5, 6, 7] }, columns: [], params: { name: "row_in_group", start: 0, groupBy: null } },
    { name: "missing group values form one group", data: { g: ["a", null, "a", null, "b"] }, columns: [], params: { name: "row_in_group", start: 0, groupBy: "g" } },
  ],
  fuzz: { seed: 61007, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 30); return { name: "", data: { g: randomTexts(r, n, { maxLen: 1, missing: 0.2 }), v: randomNumbers(r, n) }, columns: [], params: { name: "row_in_group", start: r() < 0.5 ? 0 : 1, groupBy: r() < 0.8 ? "g" : null } }; } },
});
