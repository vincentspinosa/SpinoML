/** top_n_rows against pandas.DataFrame.nlargest / nsmallest(n, column, keep) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

opSuite({
  op: "top_n_rows",
  reference: "pandas.DataFrame.nlargest / nsmallest(n, column, keep)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...["iris", "reg_small", "wine", "diabetes", "edge_ties"].flatMap((corpus, k) => {
      const col = Object.keys(corpusData(corpus))[0]!;
      return (["first", "last", "all"] as const).map((keep, j) => ({ name: `${corpus}, ${j % 2 ? "smallest" : "largest"} ${4 + k + j} by ${col}, keep ${keep}`, corpus, columns: [col], params: { n: 4 + k + j, order: j % 2 ? "smallest" : "largest", keep } }));
    }),
  ],
  edge: [
    { name: "missing values dropped", corpus: "edge_missing", columns: ["a"], params: { n: 5, order: "largest", keep: "first" } },
    { name: "ties at the boundary, all", data: { x: [1, 3, 3, 2, 3, 5] }, columns: ["x"], params: { n: 2, order: "largest", keep: "all" } },
    { name: "ties at the boundary, last", data: { x: [1, 3, 3, 2, 3, 5] }, columns: ["x"], params: { n: 3, order: "largest", keep: "last" } },
    { name: "n larger than the rows", data: { x: [2, 1, null] }, columns: ["x"], params: { n: 9, order: "smallest", keep: "first" } },
    { name: "n = 0", data: { x: [2, 1] }, columns: ["x"], params: { n: 0, order: "smallest", keep: "all" } },
  ],
  fuzz: { seed: 61002, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 25); return { name: "", data: { x: randomNumbers(r, n, { integers: r() < 0.6, missing: 0.15 }), t: randomTexts(r, n) }, columns: ["x"], params: { n: Math.floor(r() * (n + 2)), order: r() < 0.5 ? "largest" : "smallest", keep: ["first", "last", "all"][Math.floor(r() * 3)]! } }; } },
});
