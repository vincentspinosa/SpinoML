/** drop_rows_missing against pandas.DataFrame.dropna(how, subset) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "drop_rows_missing",
  reference: "pandas.DataFrame.dropna(how, subset)",
  corpus: [
    ...(["any", "all"] as const).flatMap((how) => [
      { name: `${how} over a, b, c`, corpus: "edge_missing", columns: ["a", "b", "c"], params: { how } },
      { name: `${how} over a, b`, corpus: "edge_missing", columns: ["a", "b"], params: { how } },
    ]),
    ...[0, 1, 2].flatMap((m) => [
      { name: `threshold ${m} over a, b, c`, corpus: "edge_missing", columns: ["a", "b", "c"], params: { how: "threshold", maxMissing: m } },
      { name: `threshold ${m} over every column`, corpus: "edge_missing", columns: ["a", "b", "c", "all_missing"], params: { how: "threshold", maxMissing: m } },
    ]),
  ],
  edge: [
    { name: "a column with every value missing (any)", corpus: "edge_missing", columns: ["all_missing"], params: { how: "any" } },
    { name: "text column", corpus: "edge_text", columns: ["text"], params: { how: "any" } },
  ],
  fuzz: { seed: 240, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 30); const how = ["any", "all", "threshold"][Math.floor(r() * 3)];
      return { name: "", data: { a: randomNumbers(r, n, { missing: 0.3 }), b: randomTexts(r, n, { missing: 0.3 }), c: randomNumbers(r, n, { missing: 0.3 }) }, columns: ["a", "b", "c"], params: { how, maxMissing: Math.floor(r() * 3) } }; } },
});
