/** drop_columns against pandas.DataFrame.drop(columns) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "drop_columns",
  reference: "pandas.DataFrame.drop(columns)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "edge_categories", "edge_text"].flatMap((corpus) => { const n = Object.keys(corpusData(corpus)); return [{ name: `${corpus}, first column`, corpus, columns: [n[0]!], params: {} }, { name: `${corpus}, two columns`, corpus, columns: n.slice(-2), params: {} }]; }),
  ],
  edge: [
    { name: "every column but one", corpus: "edge_missing", columns: ["a", "b", "c"], params: {} },
  ],
  fuzz: { seed: 44081, count: 60, make: (r) => { const n = 1 + Math.floor(r() * 10); return { name: "", data: { a: randomNumbers(r, n), b: randomTexts(r, n), c: randomNumbers(r, n) }, columns: [["a"], ["b"], ["a", "c"]][Math.floor(r() * 3)]!, params: {} }; } },
});
