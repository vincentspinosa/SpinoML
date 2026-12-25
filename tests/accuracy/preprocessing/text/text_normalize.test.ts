/** text_normalize against pandas Series.str.normalize(form); accents: unicodedata category Mn removed (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const ACCENTS = { w: ["café", "naïve", "Ångström", "Œuvre", "ﬁ", "①", "ｶ", "e\u0301", null, "plain"] };
opSuite({
  op: "text_normalize",
  reference: "pandas Series.str.normalize(form); accents: unicodedata category Mn removed",
  script: "preprocessing/ops3.py",
  corpus: [
    ...(["remove_accents", "NFC", "NFD", "NFKC", "NFKD"] as const).flatMap((mode) => [
      { name: `edge_text, ${mode}`, corpus: "edge_text", columns: ["text"], params: { mode } },
      { name: `accents, ${mode}`, data: ACCENTS, columns: ["w"], params: { mode } },
    ]),
  ],
  edge: [{ name: "empty and missing", data: { w: ["", null] }, types: { w: "Text" }, columns: ["w"], params: { mode: "remove_accents" } }],
  fuzz: { seed: 61012, count: 120, make: (r) => { const n = 1 + Math.floor(r() * 15); return { name: "", data: { w: randomTexts(r, n) }, columns: ["w"], params: { mode: ["remove_accents", "NFC", "NFD", "NFKC", "NFKD"][Math.floor(r() * 5)]! } }; } },
});
