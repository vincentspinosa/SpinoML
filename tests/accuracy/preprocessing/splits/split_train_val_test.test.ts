/** split_train_val_test against exact largest-remainder sizes (SpinoML's rule; sklearn rounds test_size·n up: documented divergence) (Proving scientific accuracy §3.5). Harness: ./splits.shared.ts; reference: reference/preprocessing/splits.py. */
import { splitSuite } from "./splits.shared";

const P = (validation: number, test: number, shuffle: boolean, extra: Record<string, unknown> = {}) => ({ validation, test, shuffle, seed: "3", stratify: "none", stratifyColumn: null, stratifyBins: 5, ...extra });
const SIZES: Array<[number, number]> = [[0.2, 0.2], [0.15, 0.15], [0.1, 0.3], [0.25, 0.25], [0.3, 0.1]];

splitSuite({
  op: "split_train_val_test",
  reference: "largest-remainder sizes on the typed proportions (exact); unshuffled: train, validation, test in row order",
  corpus: [
    ...["reg_small", "iris", "diabetes", "wine"].flatMap((corpus) => SIZES.map(([v, t]) => ({ name: `${corpus}, ${v} / ${t}, unshuffled`, corpus, params: P(v, t, false), compare: "membership" as const }))),
    ...["iris", "diabetes"].flatMap((corpus) => SIZES.map(([v, t]) => ({ name: `${corpus}, ${v} / ${t}, shuffled (sizes)`, corpus, params: P(v, t, true), compare: "sizes" as const }))),
    { name: "iris, stratified on the target (sizes)", corpus: "iris", params: P(0.2, 0.2, true, { stratify: "target" }), roles: { target: "target" }, compare: "sizes" },
  ],
  edge: [
    { name: "iris, stratified by a column", corpus: "iris", params: P(0.2, 0.2, true, { stratify: "column", stratifyColumn: "target" }), compare: "sizes" },
    { name: "diabetes, stratified by a numeric column in 2 bins (the minimum)", corpus: "diabetes", params: P(0.2, 0.2, true, { stratify: "column", stratifyColumn: "bmi", stratifyBins: 2 }), compare: "sizes" },
    { name: "diabetes, stratified by a numeric column in 50 bins (the maximum)", corpus: "diabetes", params: P(0.2, 0.2, true, { stratify: "column", stratifyColumn: "bmi", stratifyBins: 50 }), compare: "sizes" },
    { name: "missing values do not change the split", data: { a: [1, null, 3, null, 5, 6, 7, null, 9, 10] }, params: P(0.2, 0.2, false), compare: "membership" },
    { name: "3 rows, 1/3 / 1/3", data: { a: [1, 2, 3] }, params: P(1 / 3, 1 / 3, false), compare: "membership" },
    { name: "10 rows, 0.05 / 0.05 (ties at .5 go to the earlier partition)", data: { a: Array.from({ length: 10 }, (_, i) => i) }, params: P(0.05, 0.05, false), compare: "membership" },
    { name: "fractions summing near 1", data: { a: Array.from({ length: 20 }, (_, i) => i) }, params: P(0.45, 0.5, false), compare: "membership" },
  ],
  fuzz: { seed: 9011, count: 200, make: (r) => {
    const n = 3 + Math.floor(r() * 300);
    const v = 0.01 + Math.round(r() * 45) / 100;
    const t = 0.01 + Math.round(r() * Math.min(45, 98 - v * 100)) / 100;
    return { name: "", data: { a: Array.from({ length: n }, (_, i) => i) }, params: P(v, t, r() < 0.5), compare: "sizes" };
  } },
});
