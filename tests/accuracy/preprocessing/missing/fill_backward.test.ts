/** fill_backward against pandas bfill(limit) / groupby().bfill(limit) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomNumbers, randomTexts } from "../ops.shared";
const GAPS = { v: [1, null, null, 4, null, 6, null, null, null, 10], t: ["a", null, "b", null, null, "c", null, "d", null, null], g: ["x", "x", "y", "y", "x", "y", "x", "x", "y", "y"] };

opSuite({
  op: "fill_backward",
  reference: "pandas bfill(limit) / groupby().bfill(limit)",
  corpus: [
    ...[null, 1, 2].flatMap((limit) => [
      { name: `edge_missing a, b, c, limit ${limit}`, corpus: "edge_missing", columns: ["a", "b", "c"], params: { limit } },
      { name: `gaps and groups, limit ${limit}`, data: GAPS, columns: ["v", "t"], params: { limit, groupBy: "g" } },
      { name: `gaps without groups, limit ${limit}`, data: GAPS, columns: ["v", "t"], params: { limit } },
    ]),
    { name: "edge_text text column", corpus: "edge_text", columns: ["text"], params: {} },
  ],
  edge: [
    { name: "every value missing", corpus: "edge_missing", columns: ["all_missing"], params: {} },
    { name: "leading and trailing missing values", data: { v: [null, null, 3, null] }, columns: ["v"], params: {} },
  ],
  fuzz: { seed: 52134, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 30); const g = Array.from({ length: n }, () => ["x", "y", null][Math.floor(r() * 3)]!);
      return { name: "", data: { v: randomNumbers(r, n, { missing: 0.4 }), t: randomTexts(r, n, { missing: 0.4 }), g }, columns: ["v", "t"], params: { limit: r() < 0.5 ? null : 1 + Math.floor(r() * 3), groupBy: r() < 0.5 ? "g" : null } }; } },
});
