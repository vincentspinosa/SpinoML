/** text_length against len() in Unicode code points (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomTexts } from "../ops.shared";
import { TEXT_SETS } from "../text.fixtures";

opSuite({
  op: "text_length",
  reference: "len() in Unicode code points",
  corpus: [
    { name: "edge_text", corpus: "edge_text", columns: ["text"], params: {} },
    { name: "edge_categories", corpus: "edge_categories", columns: ["cat"], params: {} },
    { name: "edge_categories_unseen", corpus: "edge_categories_unseen", columns: ["cat"], params: {} },
    { name: "edge_dates", corpus: "edge_dates", columns: ["date"], params: {} },
    ...Object.keys(TEXT_SETS).map((k) => ({ name: k, data: TEXT_SETS[k]!, columns: ["w"], params: {} })),
    { name: "two columns", data: { a: ["ab", null], b: ["", "xyz"] }, columns: ["a", "b"], params: {} },
    { name: "astral characters", data: { w: ["🎉", "𝔸𝔹", "a🎉b"] }, columns: ["w"], params: {} },
    { name: "combining marks", data: { w: ["e\u0301", "é"] }, columns: ["w"], params: {} },
  ],
  edge: [
    { name: "empty and missing", data: { w: ["", null, " "] }, columns: ["w"], params: {} },
  ],
  fuzz: { seed: 40353, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); return { name: "", data: { w: randomTexts(r, n, { maxLen: 30 }) }, columns: ["w"], params: {} }; } },
});
