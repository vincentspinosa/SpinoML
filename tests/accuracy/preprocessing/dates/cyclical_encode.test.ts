/** cyclical_encode against sin(2πx / P), cos(2πx / P) (numpy) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "cyclical_encode",
  reference: "sin(2πx / P), cos(2πx / P) (numpy)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[24, 7, 12, 360, 1].flatMap((period) => [false, true].map((dropOriginal) => ({ name: `reg_small, period ${period}${dropOriginal ? ", drop original" : ""}`, corpus: "reg_small", columns: ["x1", "x2"], params: { period, dropOriginal } }))),
  ],
  edge: [
    { name: "period 0 → refused (division by zero)", data: { h: [0, 6, 12] }, columns: ["h"], params: { period: 0, dropOriginal: false }, refuse: /period/i },
    { name: "hours 0–23", data: { h: Array.from({ length: 24 }, (_, i) => i) }, columns: ["h"], params: { period: 24, dropOriginal: false } },
    { name: "missing values", corpus: "edge_missing", columns: ["a"], params: { period: 10, dropOriginal: false } },
  ],
  fuzz: { seed: 49491, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { period: [7, 12, 24, 365.25][Math.floor(r() * 4)]!, dropOriginal: r() < 0.5 } }; } },
});
