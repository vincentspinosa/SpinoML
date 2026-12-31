/**
 * Class-imbalance resampling, applied to TRAINING rows only:
 * validation / test rows are never resampled. Training-only (skipped on new
 * data). Inside cross-validation the evaluation module resamples per fold.
 */
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { smoteGenerate } from "../../engine/prep2-api";
import { seedOf } from "../../core/params";
import type { OperationSpec, OpContext } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { numericOf, stringsOf } from "./util";

function classesOf(ds: CanonicalDataset, ctx: OpContext): { labels: string[]; byClass: Map<string, number[]> } {
  const t = ds.columns.filter((c) => ctx.roles[c.meta.id] === "target");
  if (t.length !== 1) throw new Error(`Resampling needs exactly one target column (role); found ${t.length}.`);
  const c = t[0]!;
  const labels = stringsOf(c);
  const byClass = new Map<string, number[]>();
  for (const i of ctx.fitRows) {
    if (!c.valid[i]) continue;
    const l = byClass.get(labels[i]!) ?? [];
    l.push(i);
    byClass.set(labels[i]!, l);
  }
  if (byClass.size < 2) throw new Error("Resampling needs at least two classes in the training rows.");
  return { labels, byClass };
}

/** Dataset with existing rows (order given) + appended rows (cell values per column id). */
async function withRows(
  ds: CanonicalDataset,
  keep: number[],
  added: Array<{ id: string; from?: number; cells?: Map<string, { value: unknown; valid: boolean }> }>,
): Promise<CanonicalDataset> {
  const columns: ColumnData[] = ds.columns.map((c) => {
    const values: unknown[] = keep.map((i) => c.values[i]);
    const valid: boolean[] = keep.map((i) => c.valid[i]!);
    for (const a of added) {
      const cell = a.cells?.get(c.meta.id);
      if (cell) {
        values.push(cell.value);
        valid.push(cell.valid);
      } else if (a.from !== undefined) {
        values.push(c.values[a.from]);
        valid.push(c.valid[a.from]!);
      } else {
        values.push(c.meta.storedType === "Integer" ? 0n : c.meta.storedType === "Float" ? 0 : c.meta.storedType === "Boolean" ? false : "");
        valid.push(false);
      }
    }
    return { meta: c.meta, values: values as ColumnData["values"], valid };
  });
  const rowIds = [...keep.map((i) => ds.rowIds[i]!), ...added.map((a) => a.id)];
  return createDataset({ id: ds.id, columns, rowCount: rowIds.length, rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1 });
}

const RATIO = { name: "ratio", type: "number" as const, default: 1, min: 0, max: 1, exclusiveMin: true, basic: true, doc: "The size of each smaller class after the step, as a share of the largest one. 1: all the same size." };
const SEED = { name: "seed", type: "seed" as const, default: "0" };

const smote: OperationSpec = {
  id: "smote",
  version: 1,
  family: "imbalance",
  label: "SMOTE over-sampling",
  doc: {
    summary: "Create synthetic training rows for the smaller classes by interpolating between a row and one of its k nearest same-class neighbours (selected numeric columns). Rows with a missing cell in the selected columns are not used to make synthetic rows. Other columns of synthetic rows are missing; the target is the class.",
    formula: "x_new = x_i + u·(x_nn − x_i), u ~ U[0, 1)",
    reference: "imblearn.over_sampling.SMOTE(k_neighbors, sampling_strategy)",
  },
  params: [RATIO, { name: "k", type: "int", default: 5, min: 1, basic: true, doc: "How many of the nearest rows of the same answer a new row can be made from (fewer when the class has fewer rows)." }, SEED],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "stateless",
  trainingOnly: true,
  async apply(ds, cols, p, _s, ctx) {
    const { byClass } = classesOf(ds, ctx);
    const target = ds.columns.find((c) => ctx.roles[c.meta.id] === "target")!;
    const maxN = [...byClass.values()].reduce((m, v) => Math.max(m, v.length), 0);
    const goal = Math.floor(maxN * (p.ratio as number));
    const num = cols.map(numericOf);
    const added: Array<{ id: string; cells: Map<string, { value: unknown; valid: boolean }> }> = [];
    let salt = 0n;
    let k = 0;
    for (const [label, rows0] of [...byClass.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
      const rows = rows0.filter((i) => num.every((c) => c.valid[i]));
      const need = goal - rows0.length;
      if (need <= 0) continue;
      if (rows.length < 2) throw new Error(`Class "${label}" has fewer than 2 complete rows: SMOTE cannot interpolate.`);
      const M: number[] = [];
      for (const i of rows) for (const c of num) M.push(c.values[i]!);
      const g = smoteGenerate(ctx.exports, M, rows.length, cols.length, p.k as number, need, seedOf(p.seed) + salt++);
      const tv = target.values[rows[0]!];
      for (let s = 0; s < need; s++) {
        const cells = new Map<string, { value: unknown; valid: boolean }>();
        cols.forEach((c, j) => {
          const v = g.rows[s * cols.length + j]!;
          cells.set(c.meta.id, { value: c.meta.storedType === "Integer" ? BigInt(Math.round(v)) : c.meta.storedType === "Boolean" ? v >= 0.5 : v, valid: true });
        });
        cells.set(target.meta.id, { value: tv, valid: true });
        added.push({ id: `smote#${++k}`, cells });
      }
    }
    const integerCols = cols.filter((c) => c.meta.storedType !== "Float").map((c) => c.meta.name);
    return {
      dataset: await withRows(ds, ds.rowIds.map((_, i) => i), added),
      diagnostics: { added: added.length },
      warnings: integerCols.length ? [`Integer / Boolean columns rounded in synthetic rows: ${integerCols.join(", ")}.`] : [],
    };
  },
  schemaEffect: (schema) => ({ schema }),
};

export const imbalanceOps: OperationSpec[] = [smote];
