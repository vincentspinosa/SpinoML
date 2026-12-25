/** pivot_wider against pandas.DataFrame.pivot(index, columns, values), rows and columns in order of first appearance (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "pivot_wider",
  reference: "pandas.DataFrame.pivot(index, columns, values), rows and columns in order of first appearance",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "iris", "wine", "diabetes", "clusters"].flatMap((corpus) => { const d = corpusData(corpus); const names = Object.keys(d).slice(0, 3); const n = Math.min(d[names[0]!]!.length, 40); const long = { id: [] as number[], var: [] as string[], val: [] as (number | string | null)[] }; for (let i = 0; i < n; i++) for (const c of names) { if ((i + c.length) % 5 === 0) continue; long.id.push(i); long.var.push(c); long.val.push(d[c]![i]!); } return [{ name: `${corpus}, long form back to wide (some cells absent)`, data: long, columns: [], params: { index: ["id"], columnsFrom: "var", valuesFrom: "val" }, noRows: true }, { name: `${corpus}, long form, numeric column names`, data: { id: long.id, var: long.var.map((v) => names.indexOf(v) + 1), val: long.val }, columns: [], params: { index: ["id"], columnsFrom: "var", valuesFrom: "val" }, noRows: true }]; }),
  ],
  edge: [
    ...["count", "sum", "mean", "median", "min", "max", "first", "last"].map((aggregation, k) => ({ name: `repeated cells, ${aggregation}${k % 2 ? ", fill 0" : ""}`, data: { id: [1, 1, 1, 2, 2, 3, 3, 3], k: ["p", "p", "q", "p", "q", "q", "q", "p"], v: [1, 4, null, 2, 5, 3, null, 7] }, columns: [], params: { index: ["id"], columnsFrom: "k", valuesFrom: "v", aggregation, fillValue: k % 2 ? 0 : null }, noRows: true })),
    { name: "a cell with only missing values: sum 0, mean missing", data: { id: [1, 1, 2], k: ["p", "p", "p"], v: [null, null, 3] }, columns: [], params: { index: ["id"], columnsFrom: "k", valuesFrom: "v", aggregation: "mean" }, noRows: true },
    { name: "two index columns", data: { a: [1, 1, 2, 2], b: ["x", "x", "y", "y"], k: ["p", "q", "p", "q"], v: [1, 2, 3, 4] }, columns: [], params: { index: ["a", "b"], columnsFrom: "k", valuesFrom: "v" }, noRows: true },
  ],
  fuzz: { seed: 38751, count: 60, make: (r) => { const n = 1 + Math.floor(r() * 6); const id: number[] = [], k: string[] = [], v: (number | null)[] = []; for (let i = 0; i < n; i++) for (const c of ["p", "q", "s"]) if (r() < 0.7) { id.push(i); k.push(c); v.push(r() < 0.1 ? null : Math.round(r() * 100)); } if (!id.length) { id.push(0); k.push("p"); v.push(1); } const aggregation = r() < 0.5 ? "none" : ["count", "sum", "mean", "median", "min", "max", "first", "last"][Math.floor(r() * 8)]!; if (aggregation !== "none") for (let d = 0; d < 3; d++) { const j = Math.floor(r() * id.length); id.push(id[j]!); k.push(k[j]!); v.push(r() < 0.2 ? null : Math.round(r() * 100)); } return { name: "", data: { id, k, v }, columns: [], params: { index: ["id"], columnsFrom: "k", valuesFrom: "v", aggregation, fillValue: aggregation !== "none" && r() < 0.3 ? -1 : null }, noRows: true }; } },
});
