/** text_count against pandas Series.str.count(pattern) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

opSuite({
  op: "text_count",
  reference: "pandas Series.str.count(pattern)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...["a", "o", "on", " ", ".", "mm"].map((pattern) => ({ name: `edge_categories, "${pattern}"`, corpus: "edge_categories", columns: ["cat"], params: { pattern, regex: false } })),
    ...["[aeiou]", "\\d", "[A-Z]+", "\\s+"].map((pattern) => ({ name: `edge_text, regex ${pattern}`, corpus: "edge_text", columns: ["text"], params: { pattern, regex: true } })),
  ],
  edge: [
    { name: "missing values stay missing", data: { w: [null, "abab", null] }, columns: ["w"], params: { pattern: "ab", regex: false } },
    { name: "non-overlapping", data: { w: ["aaaa", "aaa", "", null] }, columns: ["w"], params: { pattern: "aa", regex: false } },
    { name: "special characters are literal", data: { w: ["a.b.c", "abc", "(x)"] }, columns: ["w"], params: { pattern: ".", regex: false } },
  ],
  fuzz: { seed: 61010, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 15); const regex = r() < 0.4; return { name: "", data: { w: randomTexts(r, n) }, columns: ["w"], params: { pattern: regex ? ["[ab]", "a+", "\\d", "[^ ]"][Math.floor(r() * 4)]! : ["a", "b", " ", "ab", ",", "."][Math.floor(r() * 6)]!, regex } }; } },
});
