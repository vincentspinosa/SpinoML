/** row_aggregate against pandas DataFrame.sum / mean / std / min / max / count (axis=1), exact (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "row_aggregate",
  reference: "pandas DataFrame.sum / mean / std / min / max / count (axis=1), exact",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].map((corpus) => ({ name: `${corpus}, every statistic`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 4), params: { stats: ["sum", "mean", "std", "min", "max", "count", "l1", "l2"], prefix: "row" } })),
    ...["edge_missing", "edge_magnitudes"].map((corpus) => ({ name: `${corpus}, every statistic`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 3), params: { stats: ["sum", "mean", "std", "min", "max", "count", "l1", "l2"], prefix: "agg" } })),
  ],
  edge: [
    { name: "no statistic → refused", corpus: "reg_small", columns: ["x1", "x2"], params: { stats: [], prefix: "row" }, refuse: /stat/i },
    { name: "a constant row", data: { a: [2, 2, 1], b: [2, 2, 5], c: [2, 2, -3] }, columns: ["a", "b", "c"], params: { stats: ["sum", "mean", "std", "min", "max", "count", "l1", "l2"], prefix: "row" } },
    { name: "one present value: std missing", data: { a: [1, null], b: [null, null] }, columns: ["a", "b"], params: { stats: ["std", "mean", "count"], prefix: "row" } },
    { name: "cancellation", data: { a: [1e16, 1], b: [1, 1e16], c: [-1e16, -1e16] }, columns: ["a", "b", "c"], params: { stats: ["sum", "mean"], prefix: "row" } },
  ],
  fuzz: { seed: 55008, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 20); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n), c: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b", "c"], params: { stats: ["sum", "mean", "std", "min", "max", "count", "l1", "l2"], prefix: "row" } }; } },
});
