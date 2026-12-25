/** normalize_rows against sklearn.preprocessing.Normalizer, exact (zero rows unchanged; missing cells skipped: the norm is over the present cells) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "normalize_rows",
  reference: "sklearn.preprocessing.Normalizer, exact (zero rows unchanged; missing cells skipped: the norm is over the present cells)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => ["l1", "l2", "max"].map((norm) => ({ name: `${corpus}, ${norm}`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 4), params: { norm } }))),
  ],
  edge: [
    { name: "a constant row and a zero row", data: { a: [2, 0, 1], b: [2, 0, 3] }, columns: ["a", "b"], params: { norm: "l2" } },
    { name: "zero row unchanged", data: { a: [0, 1, -3], b: [0, 2, 4] }, columns: ["a", "b"], params: { norm: "l2" } },
    { name: "missing cells skipped", corpus: "edge_missing", columns: ["a", "b"], params: { norm: "l1" } },
    { name: "magnitudes near overflow", data: { a: [1e200, 3e-200, 1e154], b: [1e200, 4e-200, 1e154] }, columns: ["a", "b"], params: { norm: "l2" } },
  ],
  fuzz: { seed: 46132, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { norm: ["l1", "l2", "max"][Math.floor(r() * 3)]! } }; } },
});
