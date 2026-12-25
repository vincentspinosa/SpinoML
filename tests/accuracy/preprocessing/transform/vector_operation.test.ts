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
    { name: "a constant vector and a zero vector (cosine undefined)", data: { a: [1, 0, 2], b: [1, 0, 2], c: [1, 1, 0], d: [1, 0, 0] }, columns: ["a", "b"], params: { columnsB: ["c", "d"], operation: "cosine", name: "v" } },
    { name: "extreme magnitudes (squares within the float range, as numpy)", data: { a: [1e150, -3e150, 1e-150], b: [2e-150, 1e150, 5e-160], c: [-1e150, 1e150, 0], d: [0, 2e150, 1e-150] }, columns: ["a", "b"], params: { columnsB: ["c", "d"], operation: "l2_distance", name: "v" } },
    { name: "zero vector → cosine missing", data: { a: [0, 1], b: [0, 0], c: [1, 1], d: [1, 0] }, columns: ["a", "b"], params: { columnsB: ["c", "d"], operation: "cosine", name: "v" } },
    { name: "missing cell", corpus: "edge_missing", columns: ["a"], params: { columnsB: ["b"], operation: "dot", name: "v" } },
  ],
  fuzz: { seed: 31725, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 20); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n), c: randomNumbers(r, n), d: randomNumbers(r, n) }, columns: ["a", "b"], params: { columnsB: ["c", "d"], operation: ["dot", "l1_distance", "l2_distance", "cosine"][Math.floor(r() * 4)]!, name: "v" } }; } },
});
