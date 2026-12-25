/** text_case against Python str methods, with JavaScript's whitespace set for trim (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomTexts } from "../ops.shared";
import { TEXT_SETS } from "../text.fixtures";

opSuite({
  op: "text_case",
  reference: "Python str methods, with JavaScript's whitespace set for trim",
  corpus: [
    ...["trim", "lower", "upper", "lstrip", "rstrip", "title", "capitalize", "swapcase"].flatMap((mode) => [
      { name: `${mode} on edge_text`, corpus: "edge_text", columns: ["text"], params: { mode } },
      ...Object.keys(TEXT_SETS).map((k) => ({ name: `${mode} on ${k}`, data: TEXT_SETS[k]!, columns: ["w"], params: { mode } })),
    ]),
  ],
  edge: [
    { name: "missing values stay missing", data: { w: ["Abc", null, "dEF", null] }, columns: ["w"], params: { mode: "upper" } },
    { name: "title and capitalize: ß, digraphs, ligatures, apostrophes, digits", data: { w: ["straße x", "ǆemal", "ﬁne day", "they're 3rd", "ÉCOLE ü", "ΣΑΣ σας"] }, columns: ["w"], params: { mode: "title" } },
    { name: "capitalize and swapcase with ß", data: { w: ["ßa", "élan VITAL", "Ab ß"] }, columns: ["w"], params: { mode: "capitalize" } },
    { name: "swapcase", data: { w: ["ßa", "Hello WORLD", "İi"] }, columns: ["w"], params: { mode: "swapcase" } },
    { name: "upper with ß and ligatures", data: { w: ["straße", "ǆ", "ﬁ", "İstanbul", "ΣΑΣ σας"] }, columns: ["w"], params: { mode: "upper" } },
    { name: "lower with Greek sigma and dotted I", data: { w: ["ΣΑΣ", "İ", "ΑΣ ΑΣ"] }, columns: ["w"], params: { mode: "lower" } },
  ],
  fuzz: { seed: 98865, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); return { name: "", data: { w: randomTexts(r, n) }, columns: ["w"], params: { mode: ["trim", "lower", "upper", "lstrip", "rstrip", "title", "capitalize", "swapcase"][Math.floor(r() * 8)] } }; } },
});
