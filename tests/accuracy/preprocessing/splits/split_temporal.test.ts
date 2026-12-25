/** split_temporal against a time-ordered cut at the exact largest-remainder sizes (Proving scientific accuracy §3.5). Harness: ./splits.shared.ts; reference: reference/preprocessing/splits.py. */
import { splitSuite } from "./splits.shared";

const ordered = (n: number) => Array.from({ length: n }, (_, i) => i);

splitSuite({
  op: "split_temporal",
  reference: "time-ordered holdout: earliest rows → train, then validation, latest → test; largest-remainder sizes (exact)",
  corpus: [
    ...["reg_small", "iris", "diabetes", "wine"].flatMap((corpus) => [[0, 0.2], [0.2, 0.2], [0.1, 0.3], [0.25, 0.25]].map(([validation, test]) => ({
      name: `${corpus} (row order as time), ${validation} / ${test}`, data: { t: ordered(Object.values(corpusData(corpus))[0]!.length) }, params: { timeColumn: "t", validation, test }, time: "t", compare: "membership" as const,
    }))),
  ],
  edge: [
    { name: "validation 0.5 and test 0.5 (no training row) → refused", data: { t: ordered(10) }, params: { timeColumn: "t", validation: 0.5, test: 0.5 }, time: "t", compare: "membership", refuse: /train|validation|test|fraction|sum/i },
    { name: "a missing time → refused (no place in time)", data: { t: [1, 2, null, 4, 5, 6] }, params: { timeColumn: "t", validation: 0, test: 0.5 }, time: "t", compare: "membership", refuse: /missing|time/i },
    { name: "two rows", data: { t: [1, 2] }, params: { timeColumn: "t", validation: 0, test: 0.5 }, time: "t", compare: "membership" },
    { name: "ties in time", data: { t: [1, 1, 1, 2, 2, 3, 3, 3, 4, 5] }, params: { timeColumn: "t", validation: 0.2, test: 0.2 }, time: "t", compare: "membership" },
    { name: "n·train ends in .5 (tie → train)", data: { t: ordered(10) }, params: { timeColumn: "t", validation: 0, test: 0.25 }, time: "t", compare: "membership" },
  ],
  fuzz: { seed: 9137, count: 200, make: (r) => {
    const n = 2 + Math.floor(r() * 300);
    const v = r() < 0.5 ? 0 : Math.round(r() * 40) / 100;
    const t = 0.01 + Math.round(r() * Math.min(45, 98 - v * 100)) / 100;
    return { name: "", data: { t: ordered(n) }, params: { timeColumn: "t", validation: v, test: t }, time: "t", compare: "membership" };
  } },
});
import { corpusData } from "../ops.shared";
