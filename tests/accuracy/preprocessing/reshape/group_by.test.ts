/** group_by against pandas groupby(keys, sort=False).agg(...), exact (std / var ddof 1; mode: smallest of the most frequent) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "group_by",
  reference: "pandas groupby(keys, sort=False).agg(...), exact (std / var ddof 1; mode: smallest of the most frequent)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["iris", ["target"]], ["diabetes", ["sex"]], ["edge_categories", ["cat"]], ["wine", ["target"]]].flatMap(([corpus, keys]) => { const names = Object.keys(corpusData(corpus as string)).filter((c) => !(keys as string[]).includes(c)).slice(0, 2); return [["count", "sum", "mean", "median"], ["min", "max", "std", "var"], ["first", "last", "nunique", "quantile", "mode"]].map((aggregations) => ({ name: `${corpus} by ${keys}: ${aggregations.join(", ")}`, corpus: corpus as string, columns: names, params: { keys, aggregations, q: 0.3 }, noRows: true })); }),
  ],
  edge: [
    { name: "missing keys dropped, missing values skipped", corpus: "edge_missing", columns: ["b"], params: { keys: ["a"], aggregations: ["count", "sum", "mean"], q: 0.5 }, noRows: true },
    { name: "two keys", data: { k: ["a", "b", "a", "b", "a"], w: [0, 1, 0, 0, 0], v: [1, 2, 3, 4, 5] }, columns: ["v"], params: { keys: ["k", "w"], aggregations: ["sum", "mode", "std"], q: 0.5 }, noRows: true },
  ],
  fuzz: { seed: 45925, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 30); return { name: "", data: { k: Array.from({ length: n }, () => ["a", "b", "c"][Math.floor(r() * 3)]!), v: Array.from({ length: n }, () => (r() < 0.1 ? null : Math.floor(r() * 6) - 2)) }, columns: ["v"], params: { keys: ["k"], aggregations: ["count", "sum", "mean", "median", "min", "max", "std", "var", "first", "last", "nunique", "quantile", "mode"], q: Math.round(r() * 10) / 10 }, noRows: true }; } },
});
