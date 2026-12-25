/** fill_from_other against df.set_index(keys).combine_first(other.set_index(keys)) on the selected columns (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const LEFT = { id: [1, 2, 3, 4, 5, 6], city: ["Paris", null, "Lyon", null, null, "Nice"], pop: [2.1, null, null, 0.3, null, 0.34] };
const RIGHT = { id: [2, 3, 4, 7], city: ["Lille", "Lyon (other)", "Nantes", "Brest"], pop: [0.23, 0.52, null, 0.14] };
opSuite({
  op: "fill_from_other",
  reference: "df.set_index(keys).combine_first(other.set_index(keys)) on the selected columns",
  script: "preprocessing/ops3.py",
  corpus: [
    { name: "text and numbers", data: LEFT, others: { ref: RIGHT }, columns: ["city", "pop"], params: { other: "ref", leftKeys: ["id"], rightKeys: ["id"] } },
    { name: "text only", data: LEFT, others: { ref: RIGHT }, columns: ["city"], params: { other: "ref", leftKeys: ["id"], rightKeys: ["id"] } },
    { name: "numbers only", data: LEFT, others: { ref: RIGHT }, columns: ["pop"], params: { other: "ref", leftKeys: ["id"], rightKeys: ["id"] } },
    ...[1, 2, 3, 4, 5, 6, 7].map((k) => ({ name: `edge_missing filled from a shifted copy (${k})`, data: { key: Array.from({ length: 30 }, (_, i) => i), ...Object.fromEntries(["a", "b"].map((c) => [c, corpusData("edge_missing")[c]!.slice(0, 30)])) }, others: { o: { k: Array.from({ length: 30 }, (_, i) => i + k), a: Array.from({ length: 30 }, (_, i) => i * k), b: Array.from({ length: 30 }, (_, i) => (i % k ? null : -i)) } }, columns: ["a", "b"], params: { other: "o", leftKeys: ["key"], rightKeys: ["k"] } })),
  ],
  edge: [
    { name: "two keys", data: { a: [1, 1, 2], b: ["x", "y", "x"], v: [null, null, 5] }, others: { o: { a: [1, 1], b: ["y", "x"], v: [10, 20] } }, columns: ["v"], params: { other: "o", leftKeys: ["a", "b"], rightKeys: ["a", "b"] } },
    { name: "missing keys are never matched", data: { k: [1, null], v: [null, null] }, others: { o: { k: [1, 2], v: [3, 4] } }, columns: ["v"], params: { other: "o", leftKeys: ["k"], rightKeys: ["k"] } },
  ],
  fuzz: { seed: 61019, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 12); const m = 1 + Math.floor(r() * 12); const keys = [...Array(20).keys()].sort(() => r() - 0.5).slice(0, m); return { name: "", data: { k: Array.from({ length: n }, () => Math.floor(r() * 20)), v: randomNumbers(r, n, { missing: 0.5 }) }, others: { o: { k: keys, v: randomNumbers(r, m, { missing: 0.3 }) } }, columns: ["v"], params: { other: "o", leftKeys: ["k"], rightKeys: ["k"] } }; } },
});
