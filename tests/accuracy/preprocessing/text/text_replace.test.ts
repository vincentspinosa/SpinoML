/** text_replace against str.replace (literal) / re.sub (regular expression) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomTexts } from "../ops.shared";
import { TEXT_SETS } from "../text.fixtures";

opSuite({
  op: "text_replace",
  reference: "str.replace (literal) / re.sub (regular expression)",
  corpus: [
    ...([["-", "+", false], [" ", "_", false], ["ID", "", false], ["\\d", "#", true], ["[aeiou]", "*", true]] as const).flatMap(([find, replaceWith, regex]) => [
      { name: `${regex ? "regex" : "literal"} ${find} → ${replaceWith || "nothing"} on codes`, data: TEXT_SETS.codes!, columns: ["w"], params: { find, replaceWith, regex } },
      { name: `${regex ? "regex" : "literal"} ${find} → ${replaceWith || "nothing"} on sentences`, data: TEXT_SETS.sentences!, columns: ["w"], params: { find, replaceWith, regex } },
    ]),
  ],
  edge: [
    { name: "missing values stay missing", data: { w: ["abc", null, "bbb"] }, columns: ["w"], params: { find: "b", replaceWith: "x", regex: false } },
    { name: "literal with regex characters", data: { w: ["a.b.c", "a*b", null] }, columns: ["w"], params: { find: ".", replaceWith: "!", regex: false } },
    { name: "overlapping occurrences", data: { w: ["aaaa", "aaa"] }, columns: ["w"], params: { find: "aa", replaceWith: "b", regex: false } },
  ],
  fuzz: { seed: 23738, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); const find = ["a", " ", "-", "1", "ab", "é"][Math.floor(r() * 6)]!; return { name: "", data: { w: randomTexts(r, n) }, columns: ["w"], params: { find, replaceWith: ["", "X", "--"][Math.floor(r() * 3)], regex: false } }; } },
});
