/** replace_values against pandas.Series.replace(values, value | NaN) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

opSuite({
  op: "replace_values",
  reference: "pandas.Series.replace(values, value | NaN)",
  script: "preprocessing/ops3.py",
  corpus: [
    { name: "iris target 0 → missing", corpus: "iris", columns: ["target"], params: { values: ["0"], replaceWith: null } },
    { name: "iris target 1, 2 → 9", corpus: "iris", columns: ["target"], params: { values: ["1", "2"], replaceWith: "9" } },
    { name: "iris sepal 5.1 and 4.9 → 0.5", corpus: "iris", columns: ["sepal_length_cm", "sepal_width_cm"], params: { values: ["5.1", "4.9"], replaceWith: "0.5" } },
    { name: "edge_categories common → rare", corpus: "edge_categories", columns: ["cat"], params: { values: ["common"], replaceWith: "rare" } },
    { name: "edge_categories two values → missing", corpus: "edge_categories", columns: ["cat"], params: { values: ["common", "rare_1"], replaceWith: null } },
    { name: "edge_text accents → missing", corpus: "edge_text", columns: ["text"], params: { values: ["Zürich", "naïve café", "東京"], replaceWith: null } },
    { name: "edge_text value → other text", corpus: "edge_text", columns: ["text"], params: { values: ["UPPER lower"], replaceWith: "x" } },
    { name: "edge_ties 0 and 1 → -1", corpus: "edge_ties", columns: ["x", "y"], params: { values: ["0", "1"], replaceWith: "-1" } },
    { name: "edge_duplicates 0 → missing", corpus: "edge_duplicates", columns: ["a", "b"], params: { values: ["0"], replaceWith: null } },
    { name: "edge_missing: no match", corpus: "edge_missing", columns: ["a"], params: { values: ["123456"], replaceWith: "0" } },
  ],
  edge: [
    { name: "numbers compare by value (2 = 2.0)", data: { a: [2, 2.5, null, 3] }, columns: ["a"], params: { values: ["2.0", "3"], replaceWith: "7" } },
    { name: "booleans", data: { b: [1, 0, 1, null] }, types: { b: "Boolean" }, columns: ["b"], params: { values: ["true"], replaceWith: "false" } },
    { name: "dates", data: { d: ["2020-01-01", "2021-05-05", null] }, types: { d: "Date" }, columns: ["d"], params: { values: ["2020-01-01"], replaceWith: "1999-12-31" } },
    { name: "integers get a decimal", data: { i: [1, 2, 3] }, types: { i: "Integer" }, columns: ["i"], params: { values: ["2"], replaceWith: "2.5" } },
  ],
  fuzz: { seed: 61005, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); const num = r() < 0.5; const data = num ? { v: randomNumbers(r, n, { integers: true }) } : { v: randomTexts(r, n, { maxLen: 1 }) }; const pick = () => String(num ? Math.round((r() - 0.5) * 20) : ["a", "b", "Z", "1"][Math.floor(r() * 4)]); return { name: "", data, columns: ["v"], params: { values: [pick(), pick()], replaceWith: r() < 0.4 ? null : pick() } }; } },
});
