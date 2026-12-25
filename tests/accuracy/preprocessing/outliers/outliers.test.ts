/** outliers against the documented training bounds, exact (z with the sample σ, modified z, IQR, percentile); cap, set missing, training median, or flag (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

const P = { method: "iqr", zThreshold: 3, modZThreshold: 3.5, iqrMultiplier: 1.5, percentileLow: 0.05, percentileHigh: 0.95, action: "cap" };

opSuite({
  op: "outliers",
  reference: "the documented training bounds, exact (z with the sample σ, modified z, IQR, percentile); cap, set missing, training median, or flag",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["diabetes", "wine", "anomaly"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)).slice(0, 2); return [["z", "cap"], ["mod_z", "set_missing"], ["iqr", "replace_median"], ["percentile", "flag"], ["iqr", "cap"]].map(([method, action], k) => ({ name: `${corpus}, ${method}, ${action}${k % 2 ? ", 70/30 split" : ""}`, corpus, columns: names, params: { ...P, method, action, zThreshold: 2 }, split: k % 2 === 1 })); }),
  ],
  edge: [
    { name: "no spread: nothing flagged", corpus: "edge_constant", columns: ["const"], params: { ...P, method: "z", action: "cap" } },
    { name: "missing values untouched", data: { a: [1, 2, null, 3, 100, -50, 2, 2] }, columns: ["a"], params: { ...P, method: "iqr", action: "cap" } },
  ],
  fuzz: { seed: 54281, count: 120, make: (r) => { const n = 4 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n) }, columns: ["a"], params: { ...P, method: ["z", "mod_z", "iqr", "percentile"][Math.floor(r() * 4)]!, action: ["cap", "set_missing", "replace_median", "flag"][Math.floor(r() * 4)]!, zThreshold: 1.5 }, split: r() < 0.4 && n >= 6 }; } },
});
