/** cumulative against pandas.Series.cumsum / cummin / cummax and a running mean (within groups), exact; missing stays missing (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

const CASES: Array<[string, Record<string, unknown>]> = [["sum", { stat: "sum", groupBy: null }], ["mean", { stat: "mean", groupBy: null }], ["min", { stat: "min", groupBy: null }], ["max", { stat: "max", groupBy: null }], ["count", { stat: "count", groupBy: null }], ["std", { stat: "std", groupBy: null }], ["var", { stat: "var", groupBy: null }], ["median", { stat: "median", groupBy: null }], ["prod", { stat: "prod", groupBy: null }]];

opSuite({
  op: "cumulative",
  reference: "pandas.Series.cumsum / cummin / cummax and a running mean (within groups), exact; missing stays missing",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)).slice(0, 2); return CASES.filter(([label]) => label !== "prod").map(([label, params]) => ({ name: `${corpus}, ${label}`, corpus, columns: names, params })); }),
  ],
  edge: [
    { name: "a constant column", corpus: "edge_constant", columns: ["const"], params: { stat: "var", groupBy: null } },
    { name: "extreme magnitudes (overflow of the sum)", corpus: "edge_magnitudes", columns: ["huge", "tiny", "mixed"], params: { stat: "sum", groupBy: null } },
    { name: "extreme magnitudes: product (underflow)", corpus: "edge_magnitudes", columns: ["tiny", "subnormal"], params: { stat: "prod", groupBy: null } },
    { name: "product of values near 1, with missing values", data: { x: [1.5, null, 0.5, 2, -1.25, null, 3, 0.1] }, columns: ["x"], params: { stat: "prod", groupBy: null } },
    { name: "std and var need two values", data: { g: ["a", "b", "a", "b", "b"], x: [1, 2, null, 4, 7] }, columns: ["x"], params: { stat: "std", groupBy: "g" } },
    { name: "groups and missing values", data: { g: ["a", "b", "a", "b", "a", "b", null, "a"], x: [1, 0, 3, null, 5, 2, 4, null] }, columns: ["x"], params: { ...CASES[0]![1], groupBy: "g" } },
    { name: "missing values", corpus: "edge_missing", columns: ["a"], params: CASES[1]![1] },
  ],
  fuzz: { seed: 12310, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 25); return { name: "", data: { g: Array.from({ length: n }, () => ["a", "b"][Math.floor(r() * 2)]!), x: randomNumbers(r, n) }, columns: ["x"], params: { ...CASES[Math.floor(r() * CASES.length)]![1], groupBy: r() < 0.5 ? "g" : null } }; } },
});
