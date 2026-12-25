/** target_encode against sklearn.preprocessing.TargetEncoder(smooth) fitted on the training rows, compared on the test rows (training rows get out-of-fold values from random folds) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "target_encode",
  reference: "sklearn.preprocessing.TargetEncoder(smooth) fitted on the training rows, compared on the test rows (training rows get out-of-fold values from random folds)",
  script: "preprocessing/ops2.py",
  tol: 1e-10,
  corpus: [
    ...[["edge_categories", "cat", "y"], ["edge_text", "text", "n"], ["iris", "target", "sepal_length_cm"], ["diabetes", "sex", "target"]].flatMap(([corpus, c, y]) => [null, 0, 10].map((smooth) => ({ name: `${corpus}, ${c} → mean of ${y}, smooth ${smooth ?? "auto"}`, corpus: corpus!, types: { target: "Integer" as const, sex: "Text" as const }, columns: [c!], params: { smooth, folds: 5, seed: "1" }, roles: { [y!]: "target" }, split: true, testRowsOnly: true }))),
  ],
  edge: [
    { name: "diabetes, 20 folds (the maximum)", corpus: "diabetes", types: { target: "Integer", sex: "Text" }, columns: ["sex"], params: { smooth: 10, folds: 20, seed: "1" }, roles: { target: "target" }, split: true, testRowsOnly: true },
    { name: "missing categories (a category of their own), test rows", data: { c: Array.from({ length: 20 }, (_, i) => (i % 5 === 1 ? null : ["a", "b", "c"][i % 3]!)), y: Array.from({ length: 20 }, (_, i) => i + 1) }, columns: ["c"], params: { smooth: 0, folds: 2, seed: "0" }, roles: { y: "target" }, split: true, testRowsOnly: true },
    { name: "a constant category column, test rows", data: { c: Array.from({ length: 20 }, () => "a"), y: Array.from({ length: 20 }, (_, i) => i + 1) }, columns: ["c"], params: { smooth: 0, folds: 2, seed: "0" }, roles: { y: "target" }, split: true, testRowsOnly: true },
    { name: "one training row (fewer than the folds) → refused", data: { c: ["a"], y: [3] }, columns: ["c"], params: { smooth: 0, folds: 2, seed: "0" }, roles: { y: "target" }, refuse: /folds/i },
    { name: "unseen category → overall mean", data: { s: ["a", "b", "a", "b", "a", "b", "a", "b", "z", "y"], y: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }, columns: ["s"], params: { smooth: 2, folds: 2, seed: "0" }, roles: { y: "target" }, split: true, testRowsOnly: true },
  ],
  fuzz: { seed: 11042, count: 60, make: (r) => { const n = 10 + Math.floor(r() * 30); return { name: "", data: { s: Array.from({ length: n }, () => ["a", "b", "c", "d"][Math.floor(r() * 4)]!), y: randomNumbers(r, n, { missing: 0 }) }, columns: ["s"], params: { smooth: r() < 0.5 ? null : Math.round(r() * 10), folds: 3, seed: "2" }, roles: { y: "target" }, split: true, testRowsOnly: true }; } },
});
