/** sort_rows against pandas.DataFrame.sort_values(kind="stable", na_position="last") (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "sort_rows",
  reference: "pandas.DataFrame.sort_values(kind=\"stable\", na_position=\"last\")",
  corpus: [
    ...["reg_small", "iris", "wine", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)); const last = names[names.length - 1]!;
      return [
        { name: `${corpus} by ${names[0]}`, corpus, columns: [names[0]!], params: {} },
        { name: `${corpus} by ${names[0]}, then ${last} descending (keys in table order)`, corpus, columns: [last, names[0]!], params: { descending: [last] } },
      ];
    }),
    { name: "edge_text by text (code-point order)", corpus: "edge_text", columns: ["text"], params: {} },
    { name: "edge_categories by cat descending and x (keys in table order)", corpus: "edge_categories", columns: ["cat", "x"], params: { descending: ["cat"] } },
  ],
  edge: [
    { name: "missing values last, both directions", corpus: "edge_missing", columns: ["a", "b"], params: { descending: ["b"] } },
    { name: "many ties (stability)", corpus: "edge_ties", columns: ["x"], params: {} },
    { name: "missing values first, both directions", corpus: "edge_missing", columns: ["a", "b"], params: { descending: ["b"], naPosition: "first" } },
    { name: "missing values first, one key", corpus: "edge_missing", columns: ["c"], params: { naPosition: "first" } },
  ],
  fuzz: { seed: 5371, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 30); const data = { a: randomNumbers(r, n, { integers: true }), b: randomTexts(r, n, { maxLen: 2 }), c: randomNumbers(r, n) };
      const columns = r() < 0.5 ? ["a", "c"] : ["b", "a"]; return { name: "", data, columns, params: { descending: r() < 0.5 ? [columns[0]!] : [], naPosition: r() < 0.5 ? "first" : "last" } }; } },
});
