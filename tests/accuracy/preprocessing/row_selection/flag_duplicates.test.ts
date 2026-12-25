/** flag_duplicates against pandas.DataFrame.duplicated(subset, keep) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

opSuite({
  op: "flag_duplicates",
  reference: "pandas.DataFrame.duplicated(subset, keep)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...(["first", "last", "none"] as const).flatMap((keep) => [
      { name: `edge_duplicates a, b, keep ${keep}`, corpus: "edge_duplicates", columns: ["a", "b"], params: { keep, name: "is_duplicate" } },
      { name: `edge_duplicates y, keep ${keep}`, corpus: "edge_duplicates", columns: ["y"], params: { keep, name: "is_duplicate" } },
      { name: `edge_categories cat, keep ${keep}`, corpus: "edge_categories", columns: ["cat"], params: { keep, name: "dup" } },
      { name: `iris target, keep ${keep}`, corpus: "iris", columns: ["target"], params: { keep, name: "is_duplicate" } },
    ]),
  ],
  edge: [
    { name: "missing values are equal", corpus: "edge_missing", columns: ["all_missing"], params: { keep: "first", name: "is_duplicate" } },
    { name: "name taken", data: { is_duplicate: [1, 1, 2] }, columns: ["is_duplicate"], params: { keep: "first", name: "is_duplicate" } },
  ],
  fuzz: { seed: 61003, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 25); return { name: "", data: { a: randomNumbers(r, n, { integers: true, missing: 0.2 }).map((x) => (x === null ? null : (x as number) % 3)), b: randomTexts(r, n, { maxLen: 1, missing: 0.2 }) }, columns: r() < 0.5 ? ["a", "b"] : ["b"], params: { keep: ["first", "last", "none"][Math.floor(r() * 3)]!, name: "is_duplicate" } }; } },
});
