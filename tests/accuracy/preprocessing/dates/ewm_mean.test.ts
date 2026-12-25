/** ewm_mean against pandas Series.ewm(span | com | halflife | alpha, adjust, ignore_na, min_periods).mean() (within groups) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const CASES: Array<[string, Record<string, unknown>]> = [["span 3", { form: "span", value: 3, adjust: true, ignoreNa: false, minPeriods: 0 }], ["com 0.5, not adjusted", { form: "com", value: 0.5, adjust: false, ignoreNa: false, minPeriods: 0 }], ["half-life 2, ignore missing", { form: "halflife", value: 2, adjust: true, ignoreNa: true, minPeriods: 0 }], ["alpha 0.3, min 3", { form: "alpha", value: 0.3, adjust: true, ignoreNa: false, minPeriods: 3 }]];
opSuite({
  op: "ewm_mean",
  reference: "pandas Series.ewm(span | com | halflife | alpha, adjust, ignore_na, min_periods).mean() (within groups)",
  script: "preprocessing/ops3.py",
  tol: 1e-10,
  corpus: [
    ...["reg_small", "diabetes", "iris"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)).slice(0, 2); return CASES.map(([label, params]) => ({ name: `${corpus}, ${label}`, corpus, columns: names, params: { ...params, groupBy: null } })); }),
  ],
  edge: [
    { name: "com 0 (alpha 1: the values themselves)", corpus: "reg_small", columns: ["x1"], params: { form: "com", value: 0, adjust: true, ignoreNa: false, minPeriods: 0, groupBy: null } },
    { name: "span 0 → refused (pandas: span ≥ 1)", corpus: "reg_small", columns: ["x1"], params: { form: "span", value: 0, adjust: true, ignoreNa: false, minPeriods: 0, groupBy: null }, refuse: /span/i },
    { name: "half-life 0 → refused (pandas: halflife > 0)", corpus: "reg_small", columns: ["x1"], params: { form: "halflife", value: 0, adjust: true, ignoreNa: false, minPeriods: 0, groupBy: null }, refuse: /half/i },
    { name: "alpha 0 → refused (pandas: 0 < alpha ≤ 1)", corpus: "reg_small", columns: ["x1"], params: { form: "alpha", value: 0, adjust: true, ignoreNa: false, minPeriods: 0, groupBy: null }, refuse: /alpha/i },
    { name: "a constant column", corpus: "edge_constant", columns: ["const"], params: { form: "span", value: 3, adjust: true, ignoreNa: false, minPeriods: 0, groupBy: null } },
    { name: "extreme magnitudes", corpus: "edge_magnitudes", columns: ["huge", "tiny", "mixed"], params: { form: "span", value: 3, adjust: true, ignoreNa: false, minPeriods: 0, groupBy: null } },
    ...CASES.map(([label, params]) => ({ name: `missing values, ${label}`, corpus: "edge_missing", columns: ["a", "b"], params: { ...params, groupBy: null } })),
    { name: "groups with missing values", data: { g: ["a", "b", "a", "b", "a", null, "a"], x: [1, 2, null, 4, 5, 6, 7] }, columns: ["x"], params: { ...CASES[0]![1], groupBy: "g" } },
    { name: "every value missing", corpus: "edge_missing", columns: ["all_missing"], params: { ...CASES[0]![1], groupBy: null } },
  ],
  fuzz: { seed: 61017, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 25); const form = ["span", "com", "halflife", "alpha"][Math.floor(r() * 4)]!; const value = form === "alpha" ? Math.round((0.05 + r() * 0.95) * 100) / 100 : form === "span" ? 1 + Math.floor(r() * 9) : Math.round(r() * 50) / 10 + (form === "halflife" ? 0.1 : 0); return { name: "", data: { g: Array.from({ length: n }, () => ["a", "b"][Math.floor(r() * 2)]!), x: randomNumbers(r, n, { missing: 0.25 }) }, columns: ["x"], params: { form, value, adjust: r() < 0.5, ignoreNa: r() < 0.5, minPeriods: Math.floor(r() * 3), groupBy: r() < 0.4 ? "g" : null } }; } },
});
