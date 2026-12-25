/** smote against imblearn SMOTE semantics: each class raised to int(ratio · n_max) with points on segments between same-class training rows (Proving scientific accuracy §3.5): random rows, so the comparison is on class counts and invariants — validation / test rows untouched, resampled rows valid. Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, type Cell, type Data, type OpCase, type Table } from "../ops.shared";

/** Random rows: class counts of the resampled training rows and invariants (the rows themselves depend on the generator). */
function summary(kind: "under" | "over" | "smote") {
  return (t: Table, c: OpCase, input: Data, train: number[] | null): Table => {
    const target = Object.entries(c.roles ?? {}).find(([, r]) => r === "target")![0];
    const n = input[target]!.length;
    const tr = new Set(train ?? Array.from({ length: n }, (_, i) => i));
    const key = (v: Cell) => (typeof v === "string" ? v : `n:${v}`);
    const counts: Record<string, number> = {};
    t.rows.forEach((r, k) => { if (r < 0 || tr.has(r)) counts[key(t.cols[target]![k]!)] = (counts[key(t.cols[target]![k]!)] ?? 0) + 1; });
    const others = t.rows.filter((r) => r >= 0 && !tr.has(r)).sort((a, b) => a - b);
    const expected = Array.from({ length: n }, (_, i) => i).filter((i) => !tr.has(i));
    const trainRows = [...tr];
    const num = (c.columns.length ? c.columns : Object.keys(input).filter((k) => k !== target));
    let valid = true;
    t.rows.forEach((r, k) => {
      if (r >= 0) return;
      if (kind === "under") { valid = false; return; }
      const cls = t.cols[target]![k];
      const same = trainRows.filter((i) => input[target]![i] === cls);
      if (kind === "over") { if (!same.some((i) => t.names.every((nm) => input[nm]![i] === t.cols[nm]![k]))) valid = false; return; }
      const x = num.map((nm) => t.cols[nm]![k] as number);
      const on = same.some((i) => same.some((j) => { let u: number | null = null; return num.every((nm, q) => { const a = input[nm]![i] as number, b = input[nm]![j] as number; if (a === b) return Math.abs(x[q]! - a) <= 1e-9 * Math.max(1, Math.abs(a)); const uu = (x[q]! - a) / (b - a); if (u === null) u = uu; return uu >= -1e-9 && uu <= 1 + 1e-9 && Math.abs(uu - u) <= 1e-7; }); }));
      if (!on) valid = false;
    });
    const cols: Record<string, Cell[]> = {};
    for (const k of Object.keys(counts).sort()) cols[`class ${k}`] = [counts[k]!];
    cols.others = [others.length];
    cols.others_intact = [JSON.stringify(others) === JSON.stringify(expected) ? 1 : 0];
    cols.rows_valid = [valid ? 1 : 0];
    return { names: Object.keys(cols), rows: [], cols };
  };
}

const imb = (n: number, minority: number) => Array.from({ length: n }, (_, i) => (i % minority === 0 ? 1 : 0));

opSuite({
  op: "smote",
  reference: "imblearn SMOTE semantics: each class raised to int(ratio · n_max) with points on segments between same-class training rows",
  script: "preprocessing/ops2.py",
  summarize: summary("smote"),
  corpus: [
    ...["bin_small", "bin_medium", "edge_imbalance", "iris", "wine"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)); const y = names.at(-1)!; return [1, 0.5].map((ratio, k) => ({ name: `${corpus}, ratio ${ratio}${k ? ", 70/30 split" : ""}`, corpus, columns: names.slice(0, 2), params: { ratio, seed: "1", k: 3 }, roles: { [y]: "target" }, split: k === 1, noRows: true })); }),
  ],
  edge: [
    { name: "edge_imbalance, k = 1 (the minimum)", corpus: "edge_imbalance", columns: ["x1", "x2", "x3", "x4", "x5"], params: { ratio: 1, seed: "0", k: 1 }, roles: { y: "target" }, noRows: true },
    { name: "already balanced", data: { x1: [1, 2, 3, 4], x2: [4, 3, 2, 1], y: [0, 1, 0, 1] }, columns: ["x1", "x2"], params: { ratio: 1, seed: "0", k: 3 }, roles: { y: "target" }, noRows: true },
  ],
  fuzz: { seed: 46884, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); return { name: "", data: { x1: randomNumbers(r, n, { missing: 0 }), x2: randomNumbers(r, n, { missing: 0 }), y: imb(n, 3 + Math.floor(r() * 3)) }, columns: ["x1", "x2"], params: { ratio: [1, 0.8, 0.5][Math.floor(r() * 3)]!, seed: String(Math.floor(r() * 100)), k: 3 }, roles: { y: "target" }, split: r() < 0.3, noRows: true }; } },
});
