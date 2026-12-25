/** text_pad against pandas Series.str.pad(width, side, fillchar) / str.zfill(width) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

opSuite({
  op: "text_pad",
  reference: "pandas Series.str.pad(width, side, fillchar) / str.zfill(width)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...(["left", "right", "both", "zeros"] as const).flatMap((side) => [
      { name: `edge_text, ${side}, width 8`, corpus: "edge_text", columns: ["text"], params: { width: 8, side, fillChar: "*" } },
      { name: `edge_categories, ${side}, width 7`, corpus: "edge_categories", columns: ["cat"], params: { width: 7, side, fillChar: " " } },
      { name: `texts, ${side}, width 5`, data: { w: ["abc", "", null, "-42", "+7", "東京x", "a  b", "ﬁ ß", "x"] }, columns: ["w"], params: { width: 5, side, fillChar: "." } },
    ]),
  ],
  edge: [
    { name: "missing values stay missing", data: { w: ["a", null, "abc"] }, columns: ["w"], params: { width: 4, side: "left", fillChar: "0" } },
    { name: "centre: odd and even margins", data: { w: ["a", "ab", "abc", "abcd"] }, columns: ["w"], params: { width: 6, side: "both", fillChar: "-" } },
    { name: "centre with an odd width", data: { w: ["a", "ab", "abc", "abcd"] }, columns: ["w"], params: { width: 7, side: "both", fillChar: "-" } },
    { name: "zfill with signs", data: { w: ["-1", "+12", "x", "--5", ""] }, columns: ["w"], params: { width: 4, side: "zeros", fillChar: " " } },
    { name: "width 0", data: { w: ["abc"] }, columns: ["w"], params: { width: 0, side: "left", fillChar: " " } },
  ],
  fuzz: { seed: 61008, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 15); return { name: "", data: { w: randomTexts(r, n, { maxLen: 6 }) }, columns: ["w"], params: { width: Math.floor(r() * 10), side: ["left", "right", "both", "zeros"][Math.floor(r() * 4)]!, fillChar: ["*", " ", "0", "é"][Math.floor(r() * 4)]! } }; } },
});
