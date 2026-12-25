/** one_hot against sklearn.preprocessing.OneHotEncoder(drop, min_frequency, handle_unknown) on the training rows; missing → <col>_nan or all zeros (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

const P = { drop: "none", minFrequency: null as number | null, handleUnknown: "ignore", missing: "indicator" };

opSuite({
  op: "one_hot",
  reference: "sklearn.preprocessing.OneHotEncoder(drop, min_frequency, handle_unknown) on the training rows; missing → <col>_nan or all zeros",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["edge_categories", ["cat"]], ["edge_text", ["text"]], ["iris", ["target"]]].flatMap(([corpus, cols]) => [
      { name: `${corpus}, all categories`, corpus: corpus as string, types: { target: "Integer" as const }, columns: cols as string[], params: P },
      { name: `${corpus}, drop first, 70/30 split`, corpus: corpus as string, types: { target: "Integer" as const }, columns: cols as string[], params: { ...P, drop: "first" }, split: true },
      { name: `${corpus}, infrequent below 3`, corpus: corpus as string, types: { target: "Integer" as const }, columns: cols as string[], params: { ...P, minFrequency: 3, handleUnknown: "infrequent" } },
      { name: `${corpus}, missing ignored`, corpus: corpus as string, types: { target: "Integer" as const }, columns: cols as string[], params: { ...P, missing: "ignore" } },
    ]),
  ],
  edge: [
    { name: "edge_categories, minimum frequency 1 (nothing infrequent)", corpus: "edge_categories", columns: ["cat"], params: { ...P, minFrequency: 1, handleUnknown: "infrequent" } },
    { name: "a constant category column", data: { c: ["a", "a", "a", "a"] }, columns: ["c"], params: P },
    { name: "one training row", data: { c: ["a"] }, columns: ["c"], params: P },
    { name: "if_binary", data: { s: ["yes", "no", "no", "yes", null] }, columns: ["s"], params: { ...P, drop: "if_binary" } },
    { name: "unknown categories in test rows → zeros", data: { s: ["a", "b", "a", "b", "a", "b", "a", "b", "z", "y"] }, columns: ["s"], params: P, split: true },
  ],
  fuzz: { seed: 39300, count: 100, make: (r) => { const n = 2 + Math.floor(r() * 30); return { name: "", data: { s: randomTexts(r, n, { maxLen: 1 }) }, columns: ["s"], params: { ...P, drop: ["none", "first", "if_binary"][Math.floor(r() * 3)]!, minFrequency: r() < 0.3 ? 2 : null, handleUnknown: r() < 0.5 ? "ignore" : "infrequent", missing: r() < 0.5 ? "indicator" : "ignore" } }; } },
});
