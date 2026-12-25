/** outliers_remove_rows against exact training bounds (z with the sample σ, modified z, IQR, percentile) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

const METHODS = [
  { method: "z", zThreshold: 3, modZThreshold: 3.5, iqrMultiplier: 1.5, percentileLow: 0.01, percentileHigh: 0.99 },
  { method: "z", zThreshold: 2, modZThreshold: 3.5, iqrMultiplier: 1.5, percentileLow: 0.01, percentileHigh: 0.99 },
  { method: "mod_z", zThreshold: 3, modZThreshold: 3.5, iqrMultiplier: 1.5, percentileLow: 0.01, percentileHigh: 0.99 },
  { method: "iqr", zThreshold: 3, modZThreshold: 3.5, iqrMultiplier: 1.5, percentileLow: 0.01, percentileHigh: 0.99 },
  { method: "iqr", zThreshold: 3, modZThreshold: 3.5, iqrMultiplier: 3, percentileLow: 0.01, percentileHigh: 0.99 },
  { method: "percentile", zThreshold: 3, modZThreshold: 3.5, iqrMultiplier: 1.5, percentileLow: 0.05, percentileHigh: 0.95 },
];
const label = (p: (typeof METHODS)[number]) => (p.method === "z" ? `z > ${p.zThreshold}` : p.method === "mod_z" ? `modified z > ${p.modZThreshold}` : p.method === "iqr" ? `IQR × ${p.iqrMultiplier}` : `outside [${p.percentileLow}, ${p.percentileHigh}]`);

opSuite({
  op: "outliers_remove_rows",
  reference: "exact (fractions) training-row bounds; numpy linear quantiles; only training rows removed",
  corpus: [
    ...["diabetes", "wine", "anomaly"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return METHODS.map((p, k) => ({ name: `${corpus}, ${label(p)}${k % 2 ? ", 70/30 split" : ""}`, corpus, columns: names.slice(0, 3), params: p, split: k % 2 === 1 }));
    }),
  ],
  edge: [
    { name: "percentile [0, 1]: nothing removed", corpus: "diabetes", columns: ["age", "bmi"], params: { ...METHODS[5]!, percentileLow: 0, percentileHigh: 1 } },
    { name: "percentile low 1, high 1 → refused", corpus: "diabetes", columns: ["age"], params: { ...METHODS[5]!, percentileLow: 1, percentileHigh: 1 }, refuse: /percentile/i },
    { name: "percentile low 0.5, high 0 → refused", corpus: "diabetes", columns: ["age"], params: { ...METHODS[5]!, percentileLow: 0.5, percentileHigh: 0 }, refuse: /percentile/i },
    { name: "modified z > 2", corpus: "diabetes", columns: ["age", "bmi"], params: { ...METHODS[2]!, modZThreshold: 2 } },
    { name: "one training row", data: { a: [5] }, columns: ["a"], params: METHODS[3]! },
    { name: "constant column (σ = 0, MAD = 0, IQR = 0)", corpus: "edge_constant", columns: ["const"], params: METHODS[0]! },
    ...METHODS.map((p) => ({ name: `ties and missing values, ${label(p)}`, data: { a: [1, 1, 1, 2, 2, 2, 3, 3, 50, null, -40, 1] }, columns: ["a"], params: p })),
    { name: "test rows are kept (split)", data: { a: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1000] }, columns: ["a"], params: METHODS[3]!, split: true },
  ],
  fuzz: { seed: 7607, count: 150, make: (r) => { const n = 4 + Math.floor(r() * 40); const p = METHODS[Math.floor(r() * METHODS.length)]!; return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: p, split: r() < 0.5 && n >= 6 }; } },
});
