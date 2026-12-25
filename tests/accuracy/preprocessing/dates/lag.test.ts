/** lag against pandas.Series.shift(k) (within groups) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

const CASES: Array<[string, Record<string, unknown>]> = [["lag 1", { periods: 1, groupBy: null }], ["lag 3", { periods: 3, groupBy: null }], ["lead 2", { periods: -2, groupBy: null }]];

opSuite({
  op: "lag",
  reference: "pandas.Series.shift(k) (within groups)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)).slice(0, 2); return CASES.map(([label, params]) => ({ name: `${corpus}, ${label}`, corpus, columns: names, params })); }),
  ],
  edge: [
    { name: "periods 0: the values themselves", corpus: "reg_small", columns: ["x1", "x2"], params: { periods: 0, groupBy: null } },
    { name: "groups and missing values", data: { g: ["a", "b", "a", "b", "a", "b", null, "a"], x: [1, 0, 3, null, 5, 2, 4, null] }, columns: ["x"], params: { ...CASES[0]![1], groupBy: "g" } },
    { name: "missing values", corpus: "edge_missing", columns: ["a"], params: CASES[1]![1] },
  ],
  fuzz: { seed: 11179, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 25); return { name: "", data: { g: Array.from({ length: n }, () => ["a", "b"][Math.floor(r() * 2)]!), x: randomNumbers(r, n) }, columns: ["x"], params: { ...CASES[Math.floor(r() * CASES.length)]![1], groupBy: r() < 0.5 ? "g" : null } }; } },
});
