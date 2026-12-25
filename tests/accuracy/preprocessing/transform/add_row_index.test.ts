/** add_row_index against a counter (Python range) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomNumbers } from "../ops.shared";

opSuite({
  op: "add_row_index",
  reference: "a counter (Python range)",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "edge_text"].flatMap((corpus) => [
      { name: `${corpus}, from 0`, corpus, columns: [], params: {} },
      { name: `${corpus}, from 1, named n_row`, corpus, columns: [], params: { start: 1, name: "n_row" } },
    ]),
  ],
  edge: [
    { name: "one row, from 1", data: { a: [1] }, columns: [], params: { start: 1 } },
  ],
  fuzz: { seed: 26254, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 40); return { name: "", data: { a: randomNumbers(r, n) }, columns: [], params: { start: Math.floor(r() * 2), name: "idx" } }; } },
});
