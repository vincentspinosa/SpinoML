/** encode_ordinal against sklearn.preprocessing.OrdinalEncoder(categories) on the training rows: code-point order, first appearance or a custom order; unknown → missing (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "encode_ordinal",
  reference: "sklearn.preprocessing.OrdinalEncoder(categories) on the training rows: code-point order, first appearance or a custom order; unknown → missing",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["edge_categories", "cat"], ["edge_text", "text"], ["iris", "target"]].flatMap(([corpus, c]) => (["lexical", "appearance"] as const).flatMap((order) => [false, true].map((split) => ({ name: `${corpus}, ${order}${split ? ", 70/30 split" : ""}`, corpus: corpus!, types: { target: "Integer" as const }, columns: [c!], params: { order, categories: [], handleUnknown: "missing" }, split })))),
  ],
  edge: [
    { name: "a constant column", data: { s: ["a", "a", "a"] }, columns: ["s"], params: { order: "lexical", categories: [], handleUnknown: "missing" } },
    { name: "one training row", data: { s: ["b"] }, columns: ["s"], params: { order: "appearance", categories: [], handleUnknown: "missing" } },
    { name: "categories that differ only by case and accents (lexical order)", data: { s: ["b", "B", "a", "é", "e", "A"] }, columns: ["s"], params: { order: "lexical", categories: [], handleUnknown: "missing" } },
    { name: "custom order", data: { s: ["low", "high", "medium", null, "low"] }, columns: ["s"], params: { order: "custom", categories: ["low", "medium", "high"], handleUnknown: "missing" } },
    { name: "unknown → missing", data: { s: ["a", "b", "a", "b", "a", "b", "a", "b", "z", "y"] }, columns: ["s"], params: { order: "lexical", categories: [], handleUnknown: "missing" }, split: true },
  ],
  fuzz: { seed: 10509, count: 100, make: (r) => { const n = 2 + Math.floor(r() * 30); return { name: "", data: { s: randomTexts(r, n, { maxLen: 2 }) }, columns: ["s"], params: { order: r() < 0.5 ? "lexical" : "appearance", categories: [], handleUnknown: "missing" }, split: r() < 0.3 && n >= 6 }; } },
});
