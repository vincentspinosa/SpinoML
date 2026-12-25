/** melt_longer against pandas.melt(id_vars, value_vars) content, row-major order (each input row's values together) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "melt_longer",
  reference: "pandas.melt(id_vars, value_vars) content, row-major order (each input row's values together)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...[["iris", ["target"]], ["reg_small", ["y"]], ["diabetes", ["sex"]], ["wine", []], ["edge_categories", ["cat"]]].map(([corpus, idVars]) => ({ name: `${corpus}, id ${idVars}`, corpus: corpus as string, columns: Object.keys(corpusData(corpus as string)).filter((c) => !(idVars as string[]).includes(c)).slice(0, 3), params: { idVars, varName: "variable", valueName: "value" }, noRows: true })),
    ...["iris", "reg_small", "clusters", "wine", "diabetes"].map((corpus) => ({ name: `${corpus}, renamed columns`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 2), params: { idVars: [], varName: "measure", valueName: "amount" }, noRows: true })),
  ],
  edge: [
    { name: "missing values kept", corpus: "edge_missing", columns: ["a", "b"], params: { idVars: ["c"], varName: "variable", valueName: "value" }, noRows: true },
  ],
  fuzz: { seed: 34665, count: 60, make: (r) => { const n = 1 + Math.floor(r() * 8); return { name: "", data: { id: Array.from({ length: n }, (_, i) => i), a: randomNumbers(r, n), b: randomNumbers(r, n) }, columns: ["a", "b"], params: { idVars: ["id"], varName: "variable", valueName: "value" }, noRows: true }; } },
});
