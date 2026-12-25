/** diff against pandas.Series.diff / pct_change(fill_method=None) (within groups), exact; a previous value of 0 → missing (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

const CASES: Array<[string, Record<string, unknown>]> = [["diff 1", { periods: 1, mode: "diff", groupBy: null }], ["pct 1", { periods: 1, mode: "pct_change", groupBy: null }], ["diff −2", { periods: -2, mode: "diff", groupBy: null }]];

opSuite({
  op: "diff",
  reference: "pandas.Series.diff / pct_change(fill_method=None) (within groups), exact; a previous value of 0 → missing",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)).slice(0, 2); return CASES.map(([label, params]) => ({ name: `${corpus}, ${label}`, corpus, columns: names, params })); }),
  ],
  edge: [
    { name: "periods 0 → refused (a difference with itself)", corpus: "reg_small", columns: ["x1", "x2"], params: { periods: 0, mode: "diff", groupBy: null }, refuse: /periods/i },
    { name: "a constant column", corpus: "edge_constant", columns: ["const", "near_const"], params: { periods: 1, mode: "pct_change", groupBy: null } },
    { name: "extreme magnitudes", corpus: "edge_magnitudes", columns: ["huge", "tiny", "subnormal", "mixed"], params: { periods: 1, mode: "diff", groupBy: null } },
    { name: "groups and missing values", data: { g: ["a", "b", "a", "b", "a", "b", null, "a"], x: [1, 0, 3, null, 5, 2, 4, null] }, columns: ["x"], params: { ...CASES[0]![1], groupBy: "g" } },
    { name: "missing values", corpus: "edge_missing", columns: ["a"], params: CASES[1]![1] },
    { name: "previous value 0", data: { x: [0, 1, 0, 0, -2] }, columns: ["x"], params: { periods: 1, mode: "pct_change", groupBy: null } },
  ],
  fuzz: { seed: 46283, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 25); return { name: "", data: { g: Array.from({ length: n }, () => ["a", "b"][Math.floor(r() * 2)]!), x: randomNumbers(r, n) }, columns: ["x"], params: { ...CASES[Math.floor(r() * CASES.length)]![1], groupBy: r() < 0.5 ? "g" : null } }; } },
});
