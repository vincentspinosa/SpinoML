/** log against numpy.log / log2 / log10 / log1p; non-positive arguments → missing (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "log",
  reference: "numpy.log / log2 / log10 / log1p; non-positive arguments → missing",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => [["e", 0], ["2", 1], ["10", 0.5], ["log1p", 0]].map(([base, shift]) => ({ name: `${corpus}, base ${base}, shift ${shift}`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 3), params: { base, shift } }))),
  ],
  edge: [
    { name: "a constant column", corpus: "edge_constant", columns: ["const", "near_const"], params: { base: "e", shift: 0 } },
    { name: "powers of 2 and 10 are exact", data: { a: [8, 1024, 0.125, 1000, 1e-5] }, columns: ["a"], params: { base: "2", shift: 0 } },
    { name: "powers of 10 are exact", data: { a: [1000, 1e-5, 1e22, 10] }, columns: ["a"], params: { base: "10", shift: 0 } },
    { name: "log1p of tiny values", data: { a: [1e-17, -1e-17, 1e-10, -0.5, -1, -2] }, columns: ["a"], params: { base: "log1p", shift: 0 } },
    { name: "non-positive → missing", data: { a: [0, -1, 2, null] }, columns: ["a"], params: { base: "e", shift: 0 } },
  ],
  fuzz: { seed: 57477, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { base: ["e", "2", "10", "log1p"][Math.floor(r() * 4)]!, shift: Math.round(r() * 4) / 2 } }; } },
});
