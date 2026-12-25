/** text_split_part against str.split (out of range → missing) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomTexts } from "../ops.shared";
import { TEXT_SETS } from "../text.fixtures";

opSuite({
  op: "text_split_part",
  reference: "str.split (out of range → missing)",
  corpus: [
    ...([["-", 1], ["-", 2], ["-", -1], ["T", 2], [":", -1]] as const).flatMap(([delimiter, part]) => [
      { name: `${delimiter} part ${part} on edge_dates`, corpus: "edge_dates", columns: ["date"], params: { delimiter, part } },
      { name: `${delimiter} part ${part} on codes`, data: TEXT_SETS.codes!, columns: ["w"], params: { delimiter, part } },
    ]),
  ],
  edge: [
    { name: "part 0 → refused (parts start at 1)", data: { w: ["a-b-c", "x", null] }, columns: ["w"], params: { delimiter: "-", part: 0 }, refuse: /part/i },
    { name: "missing values stay missing", data: { w: ["a-b-c", null, "x-y", null] }, columns: ["w"], params: { delimiter: "-", part: 2 } },
    { name: "part beyond the end", data: { w: ["a,b", "a", null, ""] }, columns: ["w"], params: { delimiter: ",", part: 3 } },
    { name: "negative beyond the start", data: { w: ["a,b", "a"] }, columns: ["w"], params: { delimiter: ",", part: -3 } },
  ],
  fuzz: { seed: 2263, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); return { name: "", data: { w: randomTexts(r, n, { maxLen: 12 }) }, columns: ["w"], params: { delimiter: [",", " ", "-", "ab"][Math.floor(r() * 4)], part: [1, 2, 3, -1, -2][Math.floor(r() * 5)] } }; } },
});
