/** text_concat against str.join in dataset column order (numbers written as JavaScript writes them) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomNumbers, randomTexts } from "../ops.shared";
import { TEXT_SETS } from "../text.fixtures";

opSuite({
  op: "text_concat",
  reference: "str.join in dataset column order (numbers written as JavaScript writes them)",
  corpus: [
    ...[" ", "-", ""].flatMap((separator) => [false, true].map((skipMissing) => ({ name: `sentences w + n, separator [${separator}], skipMissing ${skipMissing}`, data: TEXT_SETS.sentences!, columns: ["w", "n"], params: { separator, skipMissing } }))),
    { name: "edge_dates date + n", corpus: "edge_dates", columns: ["date", "n"], params: { separator: " | " } },
    { name: "edge_categories cat + x", corpus: "edge_categories", columns: ["cat", "x"], params: {} },
    { name: "codes w + n, named", data: TEXT_SETS.codes!, columns: ["w", "n"], params: { name: "code_n", skipMissing: true } },
    { name: "words w + n", data: TEXT_SETS.words!, columns: ["w", "n"], params: {} },
  ],
  edge: [
    { name: "every part missing, skipMissing", data: { a: [null, "x"], b: [null, null] }, columns: ["a", "b"], params: { skipMissing: true } },
    { name: "numbers in exponent notation", data: { a: [1e21, 1e-7, -0.5, 123456789012345680000], b: ["x", "y", "z", "w"] }, columns: ["a", "b"], params: {} },
  ],
  fuzz: { seed: 23218, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); return { name: "", data: { a: randomTexts(r, n), b: randomNumbers(r, n, { scale: 10 ** (r() * 40 - 20) }), c: randomTexts(r, n) }, columns: r() < 0.5 ? ["a", "b"] : ["a", "b", "c"], params: { separator: [" ", ",", ""][Math.floor(r() * 3)], skipMissing: r() < 0.5 } }; } },
});
