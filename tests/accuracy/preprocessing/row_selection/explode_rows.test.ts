/** explode_rows against df.assign(c = df[c].str.split(sep)).explode(c) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const TAGS = { id: [1, 2, 3, 4, 5, 6], tags: ["a|b", "c", null, "", "a||d", "|x|"] };
opSuite({
  op: "explode_rows",
  reference: "df.assign(c = df[c].str.split(sep)).explode(c)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...["|", ",", " ", ";", "b"].flatMap((separator) => [
      { name: `edge_text, separator "${separator}"`, corpus: "edge_text", columns: ["text"], params: { separator }, noRows: true },
      { name: `tags, separator "${separator}"`, data: TAGS, columns: ["tags"], params: { separator }, noRows: true },
    ]),
  ],
  edge: [
    { name: "every value missing", data: { id: [1, 2], t: [null, "a"] }, columns: ["t"], params: { separator: "," }, noRows: true },
    { name: "multi-character separator", data: { t: ["a::b::c", "d"] }, columns: ["t"], params: { separator: "::" }, noRows: true },
  ],
  fuzz: { seed: 61004, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 15); return { name: "", data: { x: randomNumbers(r, n), t: randomTexts(r, n, { maxLen: 6, missing: 0.2 }) }, columns: ["t"], params: { separator: [",", " ", "-", "a"][Math.floor(r() * 4)]! }, noRows: true }; } },
});
