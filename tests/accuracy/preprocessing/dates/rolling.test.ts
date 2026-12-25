/** rolling against pandas.Series.rolling(window, min_periods, closed) (within groups), exact sample statistics (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

const CASES: Array<[string, Record<string, unknown>]> = [["mean 3", { window: 3, stat: "mean", minPeriods: null, closed: "right", groupBy: null }], ["std 4, min 2", { window: 4, stat: "std", minPeriods: 2, closed: "right", groupBy: null }], ["max 2, previous rows", { window: 2, stat: "max", minPeriods: null, closed: "left", groupBy: null }], ["median 5, min 1", { window: 5, stat: "median", minPeriods: 1, closed: "right", groupBy: null }], ["sum 3, min 1, previous rows", { window: 3, stat: "sum", minPeriods: 1, closed: "left", groupBy: null }], ["var 3", { window: 3, stat: "var", minPeriods: null, closed: "right", groupBy: null }], ["min 3", { window: 3, stat: "min", minPeriods: null, closed: "right", groupBy: null }], ["count 3, min 2", { window: 3, stat: "count", minPeriods: 2, closed: "right", groupBy: null }], ["count 2, previous rows", { window: 2, stat: "count", minPeriods: null, closed: "left", groupBy: null }], ["quantile 0.25, window 5, min 2", { window: 5, stat: "quantile", q: 0.25, minPeriods: 2, closed: "right", groupBy: null }], ["quantile 0.9, window 3, previous rows", { window: 3, stat: "quantile", q: 0.9, minPeriods: null, closed: "left", groupBy: null }]];

opSuite({
  op: "rolling",
  reference: "pandas.Series.rolling(window, min_periods, closed) (within groups), exact sample statistics",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)).slice(0, 2); return CASES.map(([label, params]) => ({ name: `${corpus}, ${label}`, corpus, columns: names, params })); }),
  ],
  edge: [
    { name: "window 1 (the minimum)", corpus: "reg_small", columns: ["x1"], params: { window: 1, stat: "mean", minPeriods: null, closed: "right", groupBy: null } },
    { name: "quantile q = 0", corpus: "reg_small", columns: ["x1"], params: { window: 4, stat: "quantile", q: 0, minPeriods: null, closed: "right", groupBy: null } },
    { name: "quantile q = 1", corpus: "reg_small", columns: ["x1"], params: { window: 4, stat: "quantile", q: 1, minPeriods: null, closed: "right", groupBy: null } },
    { name: "a constant column: std 0", corpus: "edge_constant", columns: ["const", "near_const"], params: { window: 3, stat: "std", minPeriods: null, closed: "right", groupBy: null } },
    { name: "tied values: median", corpus: "edge_ties", columns: ["score"], params: { window: 2, stat: "median", minPeriods: null, closed: "right", groupBy: null } },
    { name: "extreme magnitudes: var of tiny and subnormal values", corpus: "edge_magnitudes", columns: ["tiny", "subnormal"], params: { window: 2, stat: "var", minPeriods: null, closed: "right", groupBy: null } },
    { name: "groups and missing values", data: { g: ["a", "b", "a", "b", "a", "b", null, "a"], x: [1, 0, 3, null, 5, 2, 4, null] }, columns: ["x"], params: { ...CASES[0]![1], groupBy: "g" } },
    { name: "missing values", corpus: "edge_missing", columns: ["a"], params: CASES[1]![1] },
  ],
  fuzz: { seed: 17705, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 25); return { name: "", data: { g: Array.from({ length: n }, () => ["a", "b"][Math.floor(r() * 2)]!), x: randomNumbers(r, n) }, columns: ["x"], params: { ...CASES[Math.floor(r() * CASES.length)]![1], groupBy: r() < 0.5 ? "g" : null } }; } },
});
