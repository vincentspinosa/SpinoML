/** transpose against pandas.DataFrame.T (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "transpose",
  reference: "pandas.DataFrame.T",
  corpus: [
    ...["reg_small", "edge_missing", "edge_constant", "edge_collinear", "edge_nonpositive"].flatMap((corpus) => {
      const d = corpusData(corpus); const num = Object.keys(d).filter((k) => d[k]!.every((v) => v === null || typeof v === "number"));
      return [
        { name: `${corpus}, every numeric column`, corpus, columns: num, params: {} },
        { name: `${corpus}, first column`, corpus, columns: [num[0]!], params: {} },
      ];
    }),
  ],
  edge: [
    { name: "labels from a numeric column", corpus: "edge_dates", load: ["n"], columns: ["n"], params: { labelColumn: "n" } },
  ],
  fuzz: { seed: 33981, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 12); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n) }, columns: r() < 0.5 ? ["a"] : ["a", "b"], params: {} }; } },
});
