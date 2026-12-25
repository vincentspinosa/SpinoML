/** impute_group against df.groupby(g)[c].transform(mean | median | most frequent) learned on the training rows; groups unseen or without a value → the overall training value (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "impute_group",
  reference: "df.groupby(g)[c].transform(mean | median | most frequent) learned on the training rows; groups unseen or without a value → the overall training value",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["iris", "target"], ["diabetes", "sex"], ["wine", "target"], ["edge_categories", "cat"]].flatMap(([corpus, g]) => { const d = corpusData(corpus!); const names = Object.keys(d).filter((c) => c !== g).slice(0, 2); const data = Object.fromEntries(Object.entries(d).map(([k, v]) => [k, names.includes(k) ? v.map((x, i) => (i % 5 === 1 ? null : x)) : v])); return (["mean", "median", "most_frequent"] as const).map((strategy, k) => ({ name: `${corpus} by ${g}, ${strategy}${k === 1 ? ", 70/30 split" : ""}`, data, columns: names, params: { groupBy: g, strategy }, split: k === 1 })); }),
  ],
  edge: [
    { name: "a missing group key", data: { g: ["a", "a", null, null, "b", "b"], v: [1, null, 5, null, 3, null] }, columns: ["v"], params: { groupBy: "g", strategy: "mean" } },
    { name: "a constant column", data: { g: ["a", "a", "b", "b"], v: [2, null, 2, null] }, columns: ["v"], params: { groupBy: "g", strategy: "median" } },
    { name: "one training row", data: { g: ["a"], v: [3] }, columns: ["v"], params: { groupBy: "g", strategy: "mean" } },
    { name: "group without a training value → overall", data: { g: ["a", "a", "b", "b", null, "c"], v: [1, 3, null, null, null, null] }, columns: ["v"], params: { groupBy: "g", strategy: "mean" } },
    { name: "categorical values", data: { g: ["a", "a", "a", "b", "b"], v: ["x", "y", null, "z", null] }, columns: ["v"], params: { groupBy: "g", strategy: "most_frequent" } },
  ],
  fuzz: { seed: 15753, count: 100, make: (r) => { const n = 2 + Math.floor(r() * 30); const v = randomNumbers(r, n, { missing: 0.3 }); if (!v.some((x) => x !== null)) v[0] = 1; return { name: "", data: { g: randomTexts(r, n, { maxLen: 1 }), v }, columns: ["v"], params: { groupBy: "g", strategy: ["mean", "median", "most_frequent"][Math.floor(r() * 3)]! }, split: r() < 0.3 && n >= 6 }; } },
});
