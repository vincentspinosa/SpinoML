/** filter_rows against an independent Python condition per case (missing condition → dropped or kept) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "filter_rows",
  reference: "an independent Python condition per case (missing condition → dropped or kept)",
  script: "preprocessing/ops2.py",
  corpus: [
    { name: "reg_small: [x1] > 0", corpus: "reg_small", columns: [], params: { formula: "[x1] > 0", missing: "drop" }, ref: 'r["x1"] > 0' },
    { name: "iris: two conditions", corpus: "iris", columns: [], params: { formula: "[sepal_length_cm] >= 5 and [petal_width_cm] < 1.5", missing: "drop" }, ref: 'r["sepal_length_cm"] >= 5 and r["petal_width_cm"] < 1.5' },
    { name: "iris: or / not", corpus: "iris", columns: [], params: { formula: "[target] == 0 or not ([sepal_width_cm] > 3)", missing: "drop" }, ref: 'r["target"] == 0 or not (r["sepal_width_cm"] > 3)' },
    { name: "diabetes: [sex] > 0", corpus: "diabetes", columns: [], params: { formula: "[sex] > 0", missing: "drop" }, ref: 'r["sex"] > 0' },
    { name: "wine: band", corpus: "wine", columns: [], params: { formula: "[alcohol] > 12.5 and [alcohol] <= 13.5", missing: "drop" }, ref: '12.5 < r["alcohol"] <= 13.5' },
    { name: "edge_categories: text", corpus: "edge_categories", columns: [], params: { formula: '[cat] == "b"', missing: "drop" }, ref: 'None if r["cat"] is None else r["cat"] == "b"' },
    { name: "clusters: arithmetic condition", corpus: "clusters", columns: [], params: { formula: "[x1] + [x2] > [x3]", missing: "drop" }, ref: 'r["x1"] + r["x2"] > r["x3"]' },
    { name: "reg_medium: nothing kept", corpus: "reg_medium", columns: [], params: { formula: "[x1] > 1000", missing: "drop" }, ref: 'r["x1"] > 1000' },
    { name: "reg_medium: everything kept", corpus: "reg_medium", columns: [], params: { formula: "[x1] > -1000", missing: "drop" }, ref: 'r["x1"] > -1000' },
  ],
  edge: [
    { name: "missing condition dropped", corpus: "edge_missing", columns: [], params: { formula: "[a] > 0", missing: "drop" }, ref: 'None if r["a"] is None else r["a"] > 0' },
    { name: "missing condition kept", corpus: "edge_missing", columns: [], params: { formula: "[a] > 0", missing: "keep" }, ref: 'None if r["a"] is None else r["a"] > 0' },
  ],
  fuzz: { seed: 14888, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 20); const t = Math.round((r() - 0.5) * 4); return { name: "", data: { a: randomNumbers(r, n, { scale: 4 }), b: randomNumbers(r, n) }, columns: [], params: { formula: `[a] > ${t}`, missing: r() < 0.5 ? "drop" : "keep" }, ref: `None if r["a"] is None else r["a"] > ${t}` }; } },
});
