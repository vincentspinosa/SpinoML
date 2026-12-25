/** reorder_columns against df[listed + others] / df[others + listed] (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

opSuite({
  op: "reorder_columns",
  reference: "df[listed + others] / df[others + listed]",
  script: "preprocessing/ops3.py",
  corpus: [
    ...["iris", "reg_small", "wine", "diabetes", "edge_missing"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [
        { name: `${corpus}, last two first`, corpus, columns: [], params: { order: names.slice(-2).reverse(), position: "first" } },
        { name: `${corpus}, first column last`, corpus, columns: [], params: { order: [names[0]!], position: "last" } },
      ];
    }),
  ],
  edge: [
    { name: "every column, reversed", data: { a: [1], b: [2], c: [3] }, columns: [], params: { order: ["c", "b", "a"], position: "first" } },
    { name: "nothing listed", data: { a: [1], b: [2] }, columns: [], params: { order: [], position: "last" } },
  ],
  fuzz: { seed: 61006, count: 100, make: (r) => { const names = ["a", "b", "c", "d", "e"]; const data = Object.fromEntries(names.map((c) => [c, randomNumbers(r, 3)])); const order = names.filter(() => r() < 0.5).sort(() => r() - 0.5); return { name: "", data, columns: [], params: { order, position: r() < 0.5 ? "first" : "last" } }; } },
});
