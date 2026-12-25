/** binarize against sklearn.preprocessing.Binarizer (missing values kept) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "binarize",
  reference: "sklearn.preprocessing.Binarizer (missing values kept)",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [0, 1.5].map((threshold) => ({ name: `${corpus}, threshold ${threshold}`, corpus, columns: names.slice(0, 3), params: { threshold } }));
    }),
  ],
  edge: [
    { name: "values equal to the threshold → 0", data: { a: [1, 1, 0.999999, 1.000001, null] }, columns: ["a"], params: { threshold: 1 } },
    { name: "missing values", corpus: "edge_missing", columns: ["a", "b"], params: { threshold: 0 } },
  ],
  fuzz: { seed: 5437, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n, { integers: r() < 0.5 }) }, columns: ["a"], params: { threshold: Math.round((r() - 0.5) * 6) / 2 } }; } },
});
