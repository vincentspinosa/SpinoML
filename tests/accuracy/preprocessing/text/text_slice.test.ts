/** text_slice against pandas Series.str.slice(start, stop, step) (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";

const SLICES: Array<[number | null, number | null, number]> = [[0, 3, 1], [1, null, 1], [-3, null, 1], [null, -1, 1], [0, null, 2], [null, null, -1], [5, 1, -1], [-2, -8, -2], [2, 2, 1], [100, null, 1]];
opSuite({
  op: "text_slice",
  reference: "pandas Series.str.slice(start, stop, step)",
  script: "preprocessing/ops3.py",
  corpus: [
    ...SLICES.map(([start, stop, step]) => ({ name: `edge_text [${start}:${stop}:${step}]`, corpus: "edge_text", columns: ["text"], params: { start, stop, step } })),
    ...SLICES.slice(0, 4).map(([start, stop, step]) => ({ name: `edge_categories [${start}:${stop}:${step}]`, corpus: "edge_categories", columns: ["cat"], params: { start, stop, step } })),
  ],
  edge: [
    { name: "stop 0: empty texts", data: { w: ["abc", "", null] }, columns: ["w"], params: { start: 0, stop: 0, step: 1 } },
    { name: "step 0 → refused (Python: ValueError)", data: { w: ["abc"] }, columns: ["w"], params: { start: null, stop: null, step: 0 }, refuse: /step/i },
    { name: "astral characters count once", data: { w: ["a🎉b", "🎉🎉", null] }, columns: ["w"], params: { start: 1, stop: null, step: 1 } }],
  fuzz: { seed: 61009, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 15); const v = () => (r() < 0.3 ? null : Math.floor((r() - 0.4) * 14)); let step = Math.floor((r() - 0.5) * 6); if (step === 0) step = 1; return { name: "", data: { w: randomTexts(r, n, { maxLen: 9 }) }, columns: ["w"], params: { start: v(), stop: v(), step } }; } },
});
