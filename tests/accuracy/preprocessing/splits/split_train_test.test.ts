/** split_train_test against exact largest-remainder sizes (SpinoML's rule; sklearn rounds test_size·n up: documented divergence) (Proving scientific accuracy §3.5). Harness: ./splits.shared.ts; reference: reference/preprocessing/splits.py. */
import { splitSuite } from "./splits.shared";

const P = (test: number, shuffle: boolean, extra: Record<string, unknown> = {}) => ({ test, shuffle, seed: "3", stratify: "none", stratifyColumn: null, stratifyBins: 5, ...extra });

splitSuite({
  op: "split_train_test",
  reference: "largest-remainder sizes on the typed proportions (exact); unshuffled: train, then test, in row order",
  corpus: [
    ...["reg_small", "iris", "diabetes", "wine"].flatMap((corpus) => [0.2, 0.25, 0.33].map((t) => ({ name: `${corpus}, test ${t}, unshuffled`, corpus, params: P(t, false), compare: "membership" as const }))),
    ...["iris", "diabetes"].flatMap((corpus) => [0.2, 0.3].map((t) => ({ name: `${corpus}, test ${t}, shuffled (sizes)`, corpus, params: P(t, true), compare: "sizes" as const }))),
  ],
  edge: [
    { name: "iris, stratified by a column", corpus: "iris", params: P(0.2, true, { stratify: "column", stratifyColumn: "target" }), compare: "sizes" },
    { name: "diabetes, stratified by a numeric column in 2 bins (the minimum)", corpus: "diabetes", params: P(0.2, true, { stratify: "column", stratifyColumn: "bmi", stratifyBins: 2 }), compare: "sizes" },
    { name: "diabetes, stratified by a numeric column in 50 bins (the maximum)", corpus: "diabetes", params: P(0.2, true, { stratify: "column", stratifyColumn: "bmi", stratifyBins: 50 }), compare: "sizes" },
    { name: "missing values do not change the split", data: { a: [1, null, 3, null, 5, 6, 7, null, 9, 10] }, params: P(0.3, false), compare: "membership" },
    { name: "2 rows, test 0.5", data: { a: [1, 2] }, params: P(0.5, false), compare: "membership" },
    { name: "10 rows, test 0.25 (tie → train)", data: { a: Array.from({ length: 10 }, (_, i) => i) }, params: P(0.25, false), compare: "membership" },
  ],
  fuzz: { seed: 9221, count: 200, make: (r) => ({ name: "", data: { a: Array.from({ length: 2 + Math.floor(r() * 300) }, (_, i) => i) }, params: P(0.01 + Math.round(r() * 97) / 100, r() < 0.5), compare: "sizes" }) },
});
