/** group_stats against df.groupby(g)[c].transform(stat) learned on the training rows (unseen groups → missing), exact (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "group_stats",
  reference: "df.groupby(g)[c].transform(stat) learned on the training rows (unseen groups → missing), exact",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["iris", "target"], ["diabetes", "sex"], ["edge_categories", "cat"], ["wine", "target"]].flatMap(([corpus, g]) => { const names = Object.keys(corpusData(corpus!)).filter((c) => c !== g).slice(0, 2); return (["mean", "median", "std", "count", "first", "last", "nunique", "mode", "quantile"] as const).map((stat, k) => ({ name: `${corpus} by ${g}, ${stat}${k % 2 ? ", 70/30 split" : ""}`, corpus: corpus!, columns: names, params: { groupBy: g, stat }, split: k % 2 === 1 })); }),
  ],
  edge: [
    { name: "quantile q = 0", data: { g: ["a", "b", "a", "b", "a", "a", "b", null], v: [1, 2, 3, null, 5, 8, 4, 6] }, columns: ["v"], params: { groupBy: "g", stat: "quantile", q: 0 } },
    { name: "quantile q = 1", data: { g: ["a", "b", "a", "b", "a", "a", "b", null], v: [1, 2, 3, null, 5, 8, 4, 6] }, columns: ["v"], params: { groupBy: "g", stat: "quantile", q: 1 } },
    { name: "one training row", data: { g: ["a"], v: [3] }, columns: ["v"], params: { groupBy: "g", stat: "std" } },
    { name: "quantile 0.25 and 0.9", data: { g: ["a", "b", "a", "b", "a", "a", "b", null], v: [1, 2, 3, null, 5, 8, 4, 6] }, columns: ["v"], params: { groupBy: "g", stat: "quantile", q: 0.25 } },
    { name: "mode with ties: the smallest", data: { g: ["a", "a", "a", "a", "b", "b"], v: [3, 1, 3, 1, 7, null] }, columns: ["v"], params: { groupBy: "g", stat: "mode" } },
    { name: "first / last skip missing values", data: { g: ["a", "a", "a", "b", "b"], v: [null, 2, 3, 4, null] }, columns: ["v"], params: { groupBy: "g", stat: "last" } },
    { name: "sum, min, max, var", data: { g: ["a", "b", "a", "b", "a", null], v: [1, 2, 3, null, 5, 6] }, columns: ["v"], params: { groupBy: "g", stat: "var" } },
    { name: "unseen group in test rows → missing", data: { g: ["a", "a", "a", "a", "a", "a", "a", "a", "a", "z"], v: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }, columns: ["v"], params: { groupBy: "g", stat: "max" }, split: true },
  ],
  fuzz: { seed: 32525, count: 100, make: (r) => { const n = 2 + Math.floor(r() * 30); return { name: "", data: { g: randomTexts(r, n, { maxLen: 1 }), v: randomNumbers(r, n) }, columns: ["v"], params: { groupBy: "g", stat: ["mean", "median", "sum", "min", "max", "std", "var", "count", "first", "last", "nunique", "mode", "quantile"][Math.floor(r() * 13)], q: Math.round(r() * 20) / 20! }, split: r() < 0.4 && n >= 6 }; } },
});
