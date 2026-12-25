/** drop_column_by_index against pandas: df.drop(columns=df.columns[index − 1]) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "drop_column_by_index",
  reference: "pandas: df.drop(columns=df.columns[index − 1])",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "edge_categories"].flatMap((corpus) => [1, 2].map((index) => ({ name: `${corpus}, column ${index}`, corpus, columns: [], params: { index } }))),
  ],
  edge: [
    { name: "last column", corpus: "edge_missing", columns: [], params: { index: 4 } },
  ],
  fuzz: { seed: 29476, count: 60, make: (r) => { const n = 1 + Math.floor(r() * 10); return { name: "", data: { a: randomNumbers(r, n), b: randomTexts(r, n), c: randomNumbers(r, n) }, columns: [], params: { index: 1 + Math.floor(r() * 3) } }; } },
});
