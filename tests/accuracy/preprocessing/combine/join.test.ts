/** join against pandas.merge semantics in SpinoML's documented row order (semi / anti as filters; one key column when the names are equal) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "join",
  reference: "pandas.merge semantics in SpinoML's documented row order (semi / anti as filters; one key column when the names are equal)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["inner", "left", "right", "full", "semi", "anti"].map((how) => ({ name: `iris ⋈ species lookup, ${how}`, corpus: "iris", columns: [], params: { other: "S", how, leftKeys: ["target"], rightKeys: ["target"], validate: "none", suffix: "_right" }, others: { S: { target: [2, 0, 3], species: ["virginica", "setosa", "unknown"] } } })),
    ...["inner", "left", "right", "full"].map((how) => ({ name: `edge_categories ⋈ many-to-many lookup, ${how}`, corpus: "edge_categories", load: ["cat", "x"], columns: [], params: { other: "M", how, leftKeys: ["cat"], rightKeys: ["code"], validate: "none", suffix: "_m" }, others: { M: { code: ["a", "b", "a", "zz"], x: [10, 20, 30, 40] } } })),
    { name: "reg_small × 3 rows, cross", corpus: "reg_small", load: ["x1", "y"], columns: [], params: { other: "C", how: "cross", leftKeys: [], rightKeys: [], validate: "none", suffix: "_c" }, others: { C: { y: [1, 2, 3] } } },
  ],
  edge: [
    { name: "validate one_to_one, unique keys on both sides", data: { k: [1, 2, 3], v: [1, 2, 3] }, columns: [], params: { other: "T", how: "left", leftKeys: ["k"], rightKeys: ["k"], validate: "one_to_one", suffix: "_t" }, others: { T: { k: [3, 1], w: [30, 10] } } },
    { name: "validate one_to_one, a repeated key → refused (pandas MergeError)", data: { k: [1, 1, 2], v: [1, 2, 3] }, columns: [], params: { other: "T", how: "left", leftKeys: ["k"], rightKeys: ["k"], validate: "one_to_one", suffix: "_t" }, others: { T: { k: [1, 2], w: [10, 20] } }, refuse: /one.to.one|unique|duplicate|repeat/i },
    { name: "validate many_to_many: every combination", data: { k: [1, 1, 2], v: [1, 2, 3] }, columns: [], params: { other: "T", how: "inner", leftKeys: ["k"], rightKeys: ["k"], validate: "many_to_many", suffix: "_t" }, others: { T: { k: [1, 1, 2], w: [10, 11, 20] } } },
    { name: "a missing key in this dataset matches nothing", data: { k: [1, null, 2], v: [1, 2, 3] }, columns: [], params: { other: "T", how: "left", leftKeys: ["k"], rightKeys: ["k"], validate: "none", suffix: "_t" }, others: { T: { k: [4, 2], w: [9, 20] } } },
    { name: "two keys", data: { a: [1, 1, 2, 2], b: ["x", "y", "x", "y"], v: [1, 2, 3, 4] }, columns: [], params: { other: "T", how: "left", leftKeys: ["a", "b"], rightKeys: ["a", "b"], validate: "none", suffix: "_t" }, others: { T: { a: [2, 1], b: ["x", "y"], w: [30, 20] } } },
    { name: "no match at all, full", data: { k: [1, 2] }, columns: [], params: { other: "T", how: "full", leftKeys: ["k"], rightKeys: ["k"], validate: "none", suffix: "_t" }, others: { T: { k: [3], z: [9] } } },
  ],
  fuzz: { seed: 11143, count: 80, make: (r) => { const n = 1 + Math.floor(r() * 10); const m = 1 + Math.floor(r() * 6); return { name: "", data: { k: Array.from({ length: n }, () => Math.floor(r() * 5)), v: randomNumbers(r, n, { missing: 0 }) }, columns: [], params: { other: "T", how: ["inner", "left", "right", "full", "semi", "anti"][Math.floor(r() * 6)]!, leftKeys: ["k"], rightKeys: ["k"], validate: "none", suffix: "_t" }, others: { T: { k: Array.from({ length: m }, () => Math.floor(r() * 5)), v: randomNumbers(r, m, { missing: 0 }) } } }; } },
});
