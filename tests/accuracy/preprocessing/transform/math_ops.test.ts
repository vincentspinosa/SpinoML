/** math_ops against numpy element-wise arithmetic, applied in order; non-finite or out-of-domain → missing (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "math_ops",
  reference: "numpy element-wise arithmetic, applied in order; non-finite or out-of-domain → missing",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => [["+ 1", "log", "* 100"], ["^ 2", "sqrt"], ["- 3", "abs", "log10"], ["/ 7", "log2", "^ 0.5"]].map((operations) => ({ name: `${corpus}: ${operations.join(", ")}`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 3), params: { operations } }))),
  ],
  edge: [
    { name: "a constant column", corpus: "edge_constant", columns: ["const"], params: { operations: ["log10"] } },
    { name: "log of 0 and negatives → missing", data: { a: [0, -1, 1, 1000, null] }, columns: ["a"], params: { operations: ["log10"] } },
    { name: "square root of a negative → missing", data: { a: [-4, 4, 0, -0.5] }, columns: ["a"], params: { operations: ["sqrt"] } },
    { name: "division by 0 → missing", data: { a: [1, 0, -2] }, columns: ["a"], params: { operations: ["/ 0"] } },
    { name: "overflow → missing", data: { a: [1e200, 2] }, columns: ["a"], params: { operations: ["^ 2"] } },
  ],
  fuzz: { seed: 27136, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { operations: Array.from({ length: 1 + Math.floor(r() * 4) }, () => ["+ 2.5", "- 1", "* 3", "/ 4", "^ 2", "^ 0.5", "log", "log2", "log10", "sqrt", "abs"][Math.floor(r() * 11)]!) } }; } },
});
