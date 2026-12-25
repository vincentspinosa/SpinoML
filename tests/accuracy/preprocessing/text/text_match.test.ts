/** text_match against Python str methods / re (equals, in list, prefix, suffix, contains, regex; case-insensitive by lower-casing); missing text → missing (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "text_match",
  reference: "Python str methods / re (equals, in list, prefix, suffix, contains, regex; case-insensitive by lower-casing); missing text → missing",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["equals", "b", []], ["in_list", "", ["a", "C"]], ["prefix", "a", []], ["suffix", "e", []], ["contains", "an", []], ["regex", "^[a-c].*e$", []]].flatMap(([mode, value, values]) => [true, false].map((caseSensitive) => ({ name: `edge_text, ${mode}${caseSensitive ? ", case-sensitive" : ""}`, corpus: mode === "equals" || mode === "in_list" ? "edge_categories" : "edge_text", columns: [mode === "equals" || mode === "in_list" ? "cat" : "text"], params: { mode, value, values, caseSensitive } }))),
  ],
  edge: [
    { name: "missing values stay missing", data: { s: ["abc", null, "xbz", null] }, columns: ["s"], params: { mode: "contains", value: "b", values: [], caseSensitive: false } },
    { name: "empty pattern matches every text", data: { s: ["a", "", null] }, columns: ["s"], params: { mode: "contains", value: "", values: [], caseSensitive: false } },
  ],
  fuzz: { seed: 53208, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 20); const mode = ["equals", "in_list", "prefix", "suffix", "contains", "regex"][Math.floor(r() * 6)]!; return { name: "", data: { s: randomTexts(r, n, { maxLen: 3 }) }, columns: ["s"], params: { mode, value: mode === "regex" ? "^[a-m]" : String.fromCharCode(97 + Math.floor(r() * 6)), values: ["a", "bc", "D"], caseSensitive: r() < 0.5 } }; } },
});
