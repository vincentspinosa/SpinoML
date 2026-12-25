/** concat_rows against pandas.concat([...], join='outer' | 'inner'), columns matched by name (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "concat_rows",
  reference: "pandas.concat([...], join='outer' | 'inner'), columns matched by name",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["iris", "reg_small", "edge_categories", "edge_missing", "diabetes"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)); const other = Object.fromEntries([...names.slice(1, 3).map((c) => [c, [1, 2, null]]), ["extra", ["p", "q", "r"]]]); return ["union", "intersection"].map((columns) => ({ name: `${corpus} + a 3-row dataset, ${columns}`, corpus, columns: [], params: { others: ["O"], columns, sourceColumn: columns === "union" ? "source" : null }, others: { O: other } })); }),
  ],
  edge: [
    { name: "two other datasets", data: { a: [1, 2], b: ["x", "y"] }, columns: [], params: { others: ["P", "Q"], columns: "union", sourceColumn: "src" }, others: { P: { b: ["z"], c: [3] }, Q: { a: [9] } } },
  ],
  fuzz: { seed: 55287, count: 60, make: (r) => { const n = 1 + Math.floor(r() * 8); const m = 1 + Math.floor(r() * 8); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n) }, columns: [], params: { others: ["O"], columns: r() < 0.5 ? "union" : "intersection", sourceColumn: null }, others: { O: r() < 0.5 ? { b: randomNumbers(r, m), c: randomNumbers(r, m) } : { a: randomNumbers(r, m) } } }; } },
});
