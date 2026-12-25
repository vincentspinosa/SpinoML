/** text_extract against re.search (ASCII classes, as in JavaScript) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomTexts } from "../ops.shared";
import { TEXT_SETS } from "../text.fixtures";

opSuite({
  op: "text_extract",
  reference: "re.search (ASCII classes, as in JavaScript)",
  corpus: [
    ...[["(\\d+)", 1], ["([A-Za-z]+)", 1], ["\\w+", 0], ["(\\d{4})-(\\d\\d)", 2], ["([a-z])\\1", 1]].flatMap(([pattern, group]) => [
      { name: `/${pattern}/ group ${group} on edge_dates`, corpus: "edge_dates", columns: ["date"], params: { pattern, group } },
      { name: `/${pattern}/ group ${group} on codes`, data: TEXT_SETS.codes!, columns: ["w"], params: { pattern, group } },
    ]),
  ],
  edge: [
    { name: "no match → missing", data: { w: ["abc", null, ""] }, columns: ["w"], params: { pattern: "(\\d+)", group: 1 } },
  ],
  fuzz: { seed: 65057, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); const [pattern, group] = ([["(\\d+)", 1], ["([a-z]+)", 1], ["[^ ]+", 0], ["(.)(.)", 2]] as const)[Math.floor(r() * 4)]!; return { name: "", data: { w: randomTexts(r, n) }, columns: ["w"], params: { pattern, group } }; } },
});
