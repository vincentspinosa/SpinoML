/** keep_rows_position against pandas head / tail / iloc (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const CORPORA = ["iris", "reg_small", "wine", "diabetes", "edge_missing"];
opSuite({
  op: "keep_rows_position",
  reference: "pandas head / tail / iloc",
  script: "preprocessing/ops3.py",
  corpus: [
    ...CORPORA.flatMap((corpus, k) => [
      { name: `${corpus}, first ${5 + k}`, corpus, columns: [], params: { mode: "first", n: 5 + k, start: 1, end: null } },
      { name: `${corpus}, last ${3 + k}`, corpus, columns: [], params: { mode: "last", n: 3 + k, start: 1, end: null } },
      { name: `${corpus}, rows ${2 + k} to ${9 + k}`, corpus, columns: [], params: { mode: "range", n: 1, start: 2 + k, end: 9 + k } },
    ]),
  ],
  edge: [
    { name: "rows 1 to 1 (end at the minimum)", corpus: "iris", columns: [], params: { mode: "range", n: 5, start: 1, end: 1 } },
    { name: "first 0", data: { a: [1, 2, 3] }, columns: [], params: { mode: "first", n: 0, start: 1, end: null } },
    { name: "more than the rows", data: { a: [1, 2, 3] }, columns: [], params: { mode: "last", n: 10, start: 1, end: null } },
    { name: "range to the end", data: { a: [1, 2, 3, 4] }, columns: [], params: { mode: "range", n: 1, start: 3, end: null } },
    { name: "range past the end", data: { a: [1, 2, 3, 4] }, columns: [], params: { mode: "range", n: 1, start: 6, end: 9 } },
  ],
  fuzz: { seed: 61001, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 30); const mode = ["first", "last", "range"][Math.floor(r() * 3)]!; const start = 1 + Math.floor(r() * (n + 2)); return { name: "", data: { a: randomNumbers(r, n), t: randomTexts(r, n) }, columns: [], params: { mode, n: Math.floor(r() * (n + 3)), start, end: r() < 0.3 ? null : start + Math.floor(r() * n) } }; } },
});
