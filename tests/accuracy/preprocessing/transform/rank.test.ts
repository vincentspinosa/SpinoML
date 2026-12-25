/** rank against pandas.Series.rank(method, pct, na_option='keep') (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "rank",
  reference: "pandas.Series.rank(method, pct, na_option='keep')",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "edge_ties", "iris"].flatMap((corpus) => ["average", "min", "max", "first", "dense"].map((method) => ({ name: `${corpus}, ${method}`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 2), params: { method, pct: method === "dense" || method === "average" } }))),
  ],
  edge: [
    ...["top", "bottom"].flatMap((naOption) => ["average", "min", "max", "first", "dense"].map((method) => ({ name: `missing values ranked ${naOption}, ${method}, pct`, corpus: "edge_missing", columns: ["a", "b"], params: { method, pct: true, naOption } }))),
    { name: "missing values kept", corpus: "edge_missing", columns: ["a"], params: { method: "average", pct: true } },
    { name: "all equal", data: { a: [2, 2, 2] }, columns: ["a"], params: { method: "average", pct: false } },
  ],
  fuzz: { seed: 50853, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { method: ["average", "min", "max", "first", "dense"][Math.floor(r() * 5)]!, pct: r() < 0.5, naOption: ["keep", "top", "bottom"][Math.floor(r() * 3)]! } }; } },
});
