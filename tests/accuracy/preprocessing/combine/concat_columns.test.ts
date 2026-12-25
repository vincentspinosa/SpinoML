/** concat_columns against pandas.concat([df, other], axis=1) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "concat_columns",
  reference: "pandas.concat([df, other], axis=1)",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "edge_text"].flatMap((corpus) => {
      const d = corpusData(corpus); const names = Object.keys(d); const n = d[names[0]!]!.length;
      const other = { [names[0]!]: Array.from({ length: n }, (_, i) => i * 0.5), extra: Array.from({ length: n }, (_, i) => (i % 3 ? `t${i}` : null)) };
      return [
        { name: `${corpus} + 2 columns (one name clash)`, corpus, columns: [], params: { other: "o" }, others: { o: other } },
        { name: `${corpus} + 2 columns, suffix _b`, corpus, columns: [], params: { other: "o", suffix: "_b" }, others: { o: other } },
      ];
    }),
  ],
  edge: [
    { name: "every name clashes", data: { a: [1, 2], b: ["x", null] }, columns: [], params: { other: "o" }, others: { o: { a: [3, 4], b: [null, "y"] } } },
  ],
  fuzz: { seed: 20485, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); return { name: "", data: { a: randomNumbers(r, n), b: randomTexts(r, n) }, columns: [], params: { other: "o" }, others: { o: { a: randomNumbers(r, n), c: randomNumbers(r, n) } } }; } },
});
