/** sample_rows against pandas.DataFrame.sample (Proving scientific accuracy §3.5): random rows, so the comparison is on what does not depend on the generator — sample size (count, or round-half-up(fraction · training rows)), validation / test rows kept, no repeat without replacement, rows taken from the input. Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, type Cell, type Data, type OpCase, type Table } from "../ops.shared";

/** Random rows: compare what does not depend on the generator. */
function summary(t: Table, c: OpCase, input: Data, train: number[] | null): Table {
  const n = input[Object.keys(input)[0]!]!.length;
  const tr = new Set(train ?? Array.from({ length: n }, (_, i) => i));
  const others = t.rows.filter((r) => r >= 0 && !tr.has(r)).sort((a, b) => a - b);
  const expectedOthers = Array.from({ length: n }, (_, i) => i).filter((i) => !tr.has(i));
  const key = (row: Cell[]) => JSON.stringify(row);
  const inputRows = new Set(Array.from({ length: n }, (_, i) => key(t.names.map((c) => input[c]![i]!))));
  const outRows = t.rows.map((_, k) => key(t.names.map((c) => t.cols[c]![k]!)));
  const sampled = t.rows.filter((r) => r < 0 || tr.has(r));
  const ids = t.rows.filter((r) => r >= 0);
  // Per stratum (stratifyBy) and weights: counts per group of the training rows, no row of weight 0 drawn.
  const kOf = (v: Cell) => (v === null ? "\u0000" : typeof v === "string" ? v : `n:${String(v)}`);
  const g = c.params.stratifyBy as string | null | undefined;
  const per = new Map<string, number>();
  if (g) for (const i of tr) per.set(kOf(input[g]![i]!), 0);
  else per.set("all", 0);
  const sampledK = t.rows.map((r, k) => (r < 0 || tr.has(r) ? k : -1)).filter((k) => k >= 0);
  for (const k of sampledK) {
    const key = g ? kOf(t.cols[g]![k]!) : "all";
    per.set(key, (per.get(key) ?? 0) + 1);
  }
  const strata = [...per.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([a, n]) => `${a}:${n}`).join("|");
  const w = c.params.weights as string | null | undefined;
  const zero = w ? sampledK.some((k) => !t.cols[w]![k]) : false;
  return { names: ["sampled", "others", "others_intact", "no_repeat", "from_input", "strata", "zero_weight_drawn"], rows: [], cols: { strata: [strata], zero_weight_drawn: [zero ? 1 : 0], sampled: [sampled.length], others: [others.length], others_intact: [JSON.stringify(others) === JSON.stringify(expectedOthers) ? 1 : 0], no_repeat: [c.params.replace ? 1 : new Set(ids).size === ids.length && ids.length === t.rows.length ? 1 : 0], from_input: [outRows.every((k) => inputRows.has(k)) ? 1 : 0] } };
}

opSuite({
  op: "sample_rows",
  reference: "pandas.DataFrame.sample: sizes and invariants (the rows themselves depend on the generator)",
  script: "preprocessing/ops2.py",
  summarize: summary,
  corpus: [
    ...["iris", "reg_small", "diabetes", "wine"].flatMap((corpus) => [
      { name: `${corpus}, 25 %`, corpus, columns: [], params: { mode: "fraction", fraction: 0.25, count: 1, replace: false, seed: "3" }, noRows: true },
      { name: `${corpus}, 10 rows with replacement, 70/30 split`, corpus, columns: [], params: { mode: "count", fraction: 0.1, count: 10, replace: true, seed: "4" }, split: true, noRows: true },
      { name: `${corpus}, 150 % with replacement`, corpus, columns: [], params: { mode: "fraction", fraction: 1.5, count: 1, replace: true, seed: "5" }, noRows: true },
    ]),
  ],
  edge: [
    ...[false, true].flatMap((replace) => [
      { name: `weights (zero and missing never drawn)${replace ? ", with replacement" : ""}`, data: { a: [1, 2, 3, 4, 5, 6, 7, 8], w: [0, 1, 2, null, 5, 0, 1, 3] }, columns: [], params: { mode: "count", fraction: 0.1, count: replace ? 12 : 4, replace, seed: "7", weights: "w" }, noRows: true },
      { name: `stratified 50 %${replace ? ", with replacement" : ""}`, data: { a: [1, 2, 3, 4, 5, 6, 7, 8, 9], g: ["x", "x", "x", "y", "y", "z", "z", "z", "z"] }, columns: [], params: { mode: "fraction", fraction: 0.5, count: 1, replace, seed: "2", stratifyBy: "g" }, noRows: true },
      { name: `stratified and weighted, 2 per group${replace ? ", with replacement" : ""}`, data: { a: [1, 2, 3, 4, 5, 6], g: ["x", "x", "x", "y", "y", "y"], w: [1, 0, 2, 3, 1, 1] }, columns: [], params: { mode: "count", fraction: 0.1, count: 2, replace, seed: "9", stratifyBy: "g", weights: "w" }, noRows: true },
    ]),
    { name: "stratified with a missing group and a 70/30 split", data: { a: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], g: ["x", "x", null, "y", "y", "y", "x", null, "y", "x", "y", "x"] }, columns: [], params: { mode: "fraction", fraction: 0.5, count: 1, replace: false, seed: "4", stratifyBy: "g" }, split: true, noRows: true },
    { name: "every row", data: { a: [1, 2, 3, 4] }, columns: [], params: { mode: "count", fraction: 0.1, count: 4, replace: false, seed: "0" }, noRows: true },
    { name: "fraction ending in .5 rounds up", data: { a: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }, columns: [], params: { mode: "fraction", fraction: 0.25, count: 1, replace: false, seed: "0" }, noRows: true },
  ],
  fuzz: { seed: 54636, count: 80, make: (r) => { const n = 2 + Math.floor(r() * 30); const replace = r() < 0.5; return { name: "", data: { a: Array.from({ length: n }, (_, i) => i), b: randomNumbers(r, n) }, columns: [], params: { mode: r() < 0.5 ? "fraction" : "count", fraction: Math.round(r() * (replace ? 20 : 18)) / 20 + 0.05, count: 1 + Math.floor(r() * (replace ? 2 * n : Math.floor(0.6 * n))), replace, seed: String(Math.floor(r() * 1000)) }, split: r() < 0.4 && n >= 6, noRows: true }; } },
});
