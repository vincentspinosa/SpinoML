/** keep_columns against pandas column selection (role columns kept) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "keep_columns",
  reference: "pandas column selection (role columns kept)",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "breast_cancer"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)); const target = names[names.length - 1]!;
      return [
        { name: `first two features of ${corpus}`, corpus, columns: names.slice(0, 2), params: {} },
        { name: `last feature of ${corpus}, target role kept`, corpus, columns: [names[names.length - 2]!], params: {}, roles: { [target]: "target" } },
      ];
    }),
  ],
  edge: [
    { name: "every column of edge_text", corpus: "edge_text", columns: ["text", "n"], params: {} },
    { name: "one column of edge_missing, id role kept", corpus: "edge_missing", columns: ["b"], params: {}, roles: { all_missing: "id" } },
  ],
  fuzz: { seed: 19825, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); const data = { a: randomNumbers(r, n), b: randomTexts(r, n), c: randomNumbers(r, n), d: randomNumbers(r, n) };
      const columns = Object.keys(data).filter(() => r() < 0.5); if (!columns.length) columns.push("a");
      return { name: "", data, columns, params: {}, roles: r() < 0.5 ? { d: "target" } : {} }; } },
});
