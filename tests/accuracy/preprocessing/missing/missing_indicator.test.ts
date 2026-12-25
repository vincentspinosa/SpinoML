/** missing_indicator against sklearn.impute.MissingIndicator(features="all") (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "missing_indicator",
  reference: "sklearn.impute.MissingIndicator(features=\"all\")",
  corpus: [
    ...["edge_missing", "reg_small", "iris", "edge_text", "edge_categories"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [
        { name: `${corpus}, every column`, corpus, columns: names, params: {} },
        { name: `${corpus}, first column`, corpus, columns: [names[0]!], params: {} },
      ];
    }),
  ],
  edge: [
    { name: "a column with every value missing", corpus: "edge_missing", columns: ["all_missing"], params: {} },
  ],
  fuzz: { seed: 2832, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n, { missing: r() }), b: randomTexts(r, n, { missing: r() }) }, columns: r() < 0.5 ? ["a"] : ["a", "b"], params: {} }; } },
});
