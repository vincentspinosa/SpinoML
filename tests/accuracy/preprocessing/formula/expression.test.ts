/** expression against an independent Python expression per case (missing operands → missing; non-finite → missing) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "expression",
  reference: "an independent Python expression per case (missing operands → missing; non-finite → missing)",
  script: "preprocessing/ops2.py",
  corpus: [
    { name: "reg_small: [x1] * 2 + [x2]", corpus: "reg_small", columns: [], params: { formula: "[x1] * 2 + [x2]", name: "f" }, ref: 'r["x1"] * 2 + r["x2"]' },
    { name: "reg_small: if([x1] > 0, [x1], -[x1])", corpus: "reg_small", columns: [], params: { formula: "if([x1] > 0, [x1], -[x1])", name: "f" }, ref: 'r["x1"] if r["x1"] > 0 else -r["x1"]' },
    { name: "reg_small: floor([x3] * 10) / 10", corpus: "reg_small", columns: [], params: { formula: "floor([x3] * 10) / 10", name: "f" }, ref: 'math.floor(r["x3"] * 10) / 10' },
    { name: "reg_small: hypot and atan2", corpus: "reg_small", columns: [], params: { formula: "hypot([x1], [x2]) + atan2([x1], [x2])", name: "f" }, ref: 'math.hypot(r["x1"], r["x2"]) + math.atan2(r["x1"], r["x2"])' },
    { name: "diabetes: [bmi] * [bp] - [s1]", corpus: "diabetes", columns: [], params: { formula: "[bmi] * [bp] - [s1]", name: "f" }, ref: 'r["bmi"] * r["bp"] - r["s1"]' },
    { name: "iris: ratio", corpus: "iris", columns: [], params: { formula: "[petal_length_cm] / [petal_width_cm]", name: "ratio" }, ref: 'r["petal_length_cm"] / r["petal_width_cm"]' },
    { name: "iris: comparison and logic", corpus: "iris", columns: [], params: { formula: "[sepal_length_cm] > 5 and not ([petal_width_cm] < 1)", name: "f" }, ref: 'float(r["sepal_length_cm"] > 5 and not (r["petal_width_cm"] < 1))' },
    { name: "wine: sign and trunc", corpus: "wine", columns: [], params: { formula: "sign([alcohol] - 13) * trunc([malic_acid])", name: "f" }, ref: '(1 if r["alcohol"] > 13 else -1 if r["alcohol"] < 13 else 0) * math.trunc(r["malic_acid"])' },
    { name: "edge_categories: text equality", corpus: "edge_categories", columns: [], params: { formula: '[cat] == "a"', name: "f" }, ref: 'None if r["cat"] is None else float(r["cat"] == "a")' },
  ],
  edge: [
    { name: "a constant column", corpus: "edge_constant", columns: [], params: { formula: "[const] * [x] - [const]", name: "f" }, ref: 'r["const"] * r["x"] - r["const"]' },
    { name: "extreme magnitudes (overflow → missing, as non-finite)", corpus: "edge_magnitudes", columns: [], params: { formula: "[huge] * [huge] + [tiny]", name: "f" }, ref: '(lambda v: v if v == v and abs(v) != float("inf") else None)(r["huge"] * r["huge"] + r["tiny"])' },
    { name: "missing operands → missing", corpus: "edge_missing", columns: [], params: { formula: "[a] + [b]", name: "f" }, ref: 'None if r["a"] is None or r["b"] is None else r["a"] + r["b"]' },
    { name: "ismissing", corpus: "edge_missing", columns: [], params: { formula: "ismissing([a])", name: "f" }, ref: 'float(r["a"] is None)' },
    { name: "division by zero → missing", data: { a: [1, 0, -1], b: [0, 0, 2] }, columns: [], params: { formula: "[a] / [b]", name: "f" }, ref: 'None if r["b"] == 0 else r["a"] / r["b"]' },
  ],
  fuzz: { seed: 56401, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 20); const k = Math.floor(r() * 3); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n) }, columns: [], params: { formula: ["[a] * [b] - [a]", "if([a] > [b], [a], [b])", "([a] + 1) * ([b] - 2)"][k]!, name: "f" }, ref: ["None if r[\"a\"] is None or r[\"b\"] is None else r[\"a\"] * r[\"b\"] - r[\"a\"]", "None if r[\"a\"] is None or r[\"b\"] is None else (r[\"a\"] if r[\"a\"] > r[\"b\"] else r[\"b\"])", "None if r[\"a\"] is None or r[\"b\"] is None else (r[\"a\"] + 1) * (r[\"b\"] - 2)"][k] }; } },
});
