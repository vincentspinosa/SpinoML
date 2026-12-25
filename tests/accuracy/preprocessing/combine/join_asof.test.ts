/** join_asof against pandas.merge_asof(left_on, right_on, by, direction, tolerance, allow_exact_matches) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const QUOTES = { t: [1, 2, 2, 5, 7, 11, 12], sym: ["A", "B", "A", "A", "B", "A", "B"], price: [10, 20, 11, 12, 21, 13, 22] };
const TRADES = { time: [0, 2, 3, 6, 7, 12, 15], sym: ["A", "A", "B", "A", "B", "B", "A"], qty: [1, 2, 3, 4, 5, 6, 7] };
const others = { quotes: QUOTES };
opSuite({
  op: "join_asof",
  reference: "pandas.merge_asof(left_on, right_on, by, direction, tolerance, allow_exact_matches)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...(["backward", "forward", "nearest"] as const).flatMap((direction) => [
      { name: `${direction}`, data: TRADES, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction, leftBy: [], rightBy: [], tolerance: null, allowExactMatches: true, suffix: "_right" } },
      { name: `${direction} by symbol`, data: TRADES, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction, leftBy: ["sym"], rightBy: ["sym"], tolerance: null, allowExactMatches: true, suffix: "_right" } },
      { name: `${direction}, tolerance 1, no exact matches`, data: TRADES, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction, leftBy: [], rightBy: [], tolerance: 1, allowExactMatches: false, suffix: "_q" } },
    ]),
    { name: "keys out of order on the left", data: { time: [7, 1, 12, 3], v: [1, 2, 3, 4] }, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction: "backward", leftBy: [], rightBy: [], tolerance: null, allowExactMatches: true, suffix: "_right" } },
  ],
  edge: [
    { name: "tolerance 0: exact matches only", data: TRADES, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction: "backward", leftBy: [], rightBy: [], tolerance: 0, allowExactMatches: true, suffix: "_right" } },
    { name: "a missing key → refused (pandas: merge keys contain null values)", data: { time: [2, null, 7] }, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction: "backward", leftBy: [], rightBy: [], tolerance: null, allowExactMatches: true, suffix: "_right" }, refuse: /missing/i },
    { name: "nothing earlier", data: { time: [-5] }, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction: "backward", leftBy: [], rightBy: [], tolerance: null, allowExactMatches: true, suffix: "_right" } },
    { name: "equal distance (nearest takes the earlier)", data: { time: [3.5, 9] }, others, columns: [], params: { other: "quotes", leftKey: "time", rightKey: "t", direction: "nearest", leftBy: [], rightBy: [], tolerance: null, allowExactMatches: true, suffix: "_right" } },
  ],
  fuzz: { seed: 61018, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 10); const m = 1 + Math.floor(r() * 10); const key = () => Math.floor(r() * 20); const sym = () => ["A", "B"][Math.floor(r() * 2)]!; const by = r() < 0.4; return { name: "", data: { time: Array.from({ length: n }, key), sym: Array.from({ length: n }, sym) }, others: { q: { t: Array.from({ length: m }, key), sym: Array.from({ length: m }, sym), price: randomNumbers(r, m) } }, columns: [], params: { other: "q", leftKey: "time", rightKey: "t", direction: ["backward", "forward", "nearest"][Math.floor(r() * 3)]!, leftBy: by ? ["sym"] : [], rightBy: by ? ["sym"] : [], tolerance: r() < 0.3 ? Math.floor(r() * 4) : null, allowExactMatches: r() < 0.7, suffix: "_right" } } as OpCase; } },
});
