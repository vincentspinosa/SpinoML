/** impute_simple against sklearn.impute.SimpleImputer on the training rows (exact mean / median; most frequent: ties → smallest; constant) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "impute_simple",
  reference: "sklearn.impute.SimpleImputer on the training rows (exact mean / median; most frequent: ties → smallest; constant)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const d = corpusData(corpus); const names = Object.keys(d).slice(0, 3);
      const data = Object.fromEntries(Object.entries(d).map(([k, v]) => [k, names.includes(k) ? v.map((x, i) => ((i * 7 + k.length) % 9 === 0 ? null : x)) : v]));
      return [false, true].map((split) => ({ name: `${corpus} with holes${split ? ", 70/30 split" : ""}`, data, columns: names, params: { strategy: ["mean", "median", "most_frequent", "constant"][corpus.length % 4]!, fillValue: "-1.5", addIndicator: split }, split }));
    }),
  ],
  edge: [
    { name: "one training row", data: { a: [3], b: [4] }, columns: ["a", "b"], params: { strategy: "mean", fillValue: "0", addIndicator: false } },
    { name: "categorical most frequent (ties → smallest)", data: { c: ["b", "a", null, "b", "a", null] }, columns: ["c"], params: { strategy: "most_frequent", fillValue: "0", addIndicator: true } },
    { name: "categorical constant", data: { c: ["b", null, "a"] }, columns: ["c"], params: { strategy: "constant", fillValue: "unknown", addIndicator: false } },
    { name: "median of an even count", corpus: "edge_missing", columns: ["a", "b"], params: { strategy: "median", fillValue: "0", addIndicator: false } },
  ],
  fuzz: { seed: 24564, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); const a = randomNumbers(r, n, { missing: 0.3, integers: r() < 0.5 }); if (!a.some((v) => v !== null)) a[0] = 1; return { name: "", data: { a }, columns: ["a"], params: { strategy: ["mean", "median", "most_frequent", "constant"][Math.floor(r() * 4)]!, fillValue: "7", addIndicator: r() < 0.5 } }; } },
});
