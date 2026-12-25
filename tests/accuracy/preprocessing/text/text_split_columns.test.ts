/** text_split_columns against pandas Series.str.split(sep, n = N − 1, expand=True) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const ROWS = { w: ["a,b,c", "d", null, "", "e,,f,g", ",x"] };
opSuite({
  op: "text_split_columns",
  reference: "pandas Series.str.split(sep, n = N − 1, expand=True)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...[2, 3, 4].flatMap((parts) => [
      { name: `rows, ",", ${parts} parts`, data: ROWS, columns: ["w"], params: { separator: ",", parts } },
      { name: `edge_text, " ", ${parts} parts`, corpus: "edge_text", columns: ["text"], params: { separator: " ", parts } },
      { name: `edge_categories, "_", ${parts} parts`, corpus: "edge_categories", columns: ["cat"], params: { separator: "_", parts } },
    ]),
    { name: "edge_text, \"a\", 2 parts", corpus: "edge_text", columns: ["text"], params: { separator: "a", parts: 2 } },
  ],
  edge: [
    { name: "names already taken", data: { w: ["a-b"], w_1: ["x"] }, columns: ["w"], params: { separator: "-", parts: 2 } },
    { name: "every value missing", data: { w: [null, null], n: [1, 2] }, types: { w: "Text" }, columns: ["w"], params: { separator: "-", parts: 3 } },
  ],
  fuzz: { seed: 61011, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 12); return { name: "", data: { w: randomTexts(r, n, { maxLen: 8 }) }, columns: ["w"], params: { separator: [",", " ", "-", "a"][Math.floor(r() * 4)]!, parts: 2 + Math.floor(r() * 3) } }; } },
});
