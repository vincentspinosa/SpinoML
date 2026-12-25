/** row_set_operation against whole rows matched by column name: union and intersection distinct (SQL UNION / INTERSECT), difference keeps every absent row (anti-join) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "row_set_operation",
  reference: "whole rows matched by column name: union and intersection distinct (SQL UNION / INTERSECT), difference keeps every absent row (anti-join)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["union", "intersection", "difference"].flatMap((operation) => ["iris", "edge_duplicates", "edge_categories"].map((corpus) => { const d = corpusData(corpus); const names = Object.keys(d); const other = Object.fromEntries(names.map((c) => [c, [...d[c]!.slice(0, 5), ...d[c]!.slice(0, 2)].reverse()])); return { name: `${corpus} vs 7 of its own rows, ${operation}`, corpus, columns: [], params: { other: "O", operation }, others: { O: other } }; })),
  ],
  edge: [
    { name: "duplicates within this dataset", data: { a: [1, 1, 2, 3, 3], b: ["x", "x", "y", "z", "z"] }, columns: [], params: { other: "O", operation: "difference" }, others: { O: { b: ["y"], a: [2] } } },
    { name: "missing cells compare equal", data: { a: [1, null], b: [null, "y"] }, columns: [], params: { other: "O", operation: "intersection" }, others: { O: { a: [null, 1], b: ["y", null] } } },
  ],
  fuzz: { seed: 30652, count: 80, make: (r) => { const n = 1 + Math.floor(r() * 10); const m = 1 + Math.floor(r() * 10); const g = (k: number) => Array.from({ length: k }, () => Math.floor(r() * 3)); return { name: "", data: { a: g(n), b: g(n) }, columns: [], params: { other: "O", operation: ["union", "intersection", "difference"][Math.floor(r() * 3)]! }, others: { O: { a: g(m), b: g(m) } } }; } },
});
