/** vector_operation against dot, L1, L2, cosine per row, exact (a missing cell or a zero vector for cosine → missing) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "vector_operation",
  reference: "dot, L1, L2, cosine per row, exact (a missing cell or a zero vector for cosine → missing)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine"].flatMap((corpus) => ["dot", "l1_distance", "l2_distance", "cosine"].map((operation) => { const n = Object.keys(corpusData(corpus)); return { name: `${corpus}, ${operation}`, corpus, columns: n.slice(0, 2), params: { columnsB: n.slice(2, 4), operation, name: "v" } }; })),
  ],
  edge: [
    { name: "zero vector → cosine missing", data: { a: [0, 1], b: [0, 0], c: [1, 1], d: [1, 0] }, columns: ["a", "b"], params: { columnsB: ["c", "d"], operation: "cosine", name: "v" } },
    { name: "missing cell", corpus: "edge_missing", columns: ["a"], params: { columnsB: ["b"], operation: "dot", name: "v" } },
  ],
  fuzz: { seed: 31725, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 20); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n), c: randomNumbers(r, n), d: randomNumbers(r, n) }, columns: ["a", "b"], params: { columnsB: ["c", "d"], operation: ["dot", "l1_distance", "l2_distance", "cosine"][Math.floor(r() * 4)]!, name: "v" } }; } },
});
