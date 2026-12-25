/** rename_column against pandas.DataFrame.rename (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "rename_column",
  reference: "pandas.DataFrame.rename",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "edge_text"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [
        { name: `rename the first column of ${corpus}`, corpus, columns: [names[0]!], params: { newName: "renamed" } },
        { name: `rename the last column of ${corpus} (Unicode name)`, corpus, columns: [names[names.length - 1]!], params: { newName: "résultat Ω" } },
      ];
    }),
  ],
  edge: [
    { name: "rename to the same name", corpus: "edge_missing", columns: ["a"], params: { newName: "a" } },
  ],
  fuzz: { seed: 1098, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 20); const data = { a: randomNumbers(r, n), b: randomTexts(r, n) }; return { name: "", data, columns: [r() < 0.5 ? "a" : "b"], params: { newName: `col_${Math.floor(r() * 1000)}` } }; } },
});
