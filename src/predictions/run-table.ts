/**
 * Prediction tables of an evaluation run (engines plan 7.4, R-G10): one row per evaluated row
 * and partition (or the out-of-fold predictions), with the partition / fold, the true and
 * predicted values, every class probability and the confidence for classifiers, and residuals
 * for regression only.
 */
import type { ExperimentResult } from "../evaluation/protocol";
import { isClassificationTask } from "../models/registry";

export interface RunTable {
  columns: string[];
  rows: Array<Array<string | number | null>>;
}

function header(r: ExperimentResult, withPartition: boolean): string[] {
  const cls = isClassificationTask(r.task) && r.labels;
  return [
    "row_id",
    ...(withPartition ? ["partition", "repeat", "fold"] : []),
    "actual",
    "predicted",
    ...(cls ? [...r.labels!.map((l) => `p(${l})`), "confidence"] : []),
    ...(r.task === "regression" ? ["residual"] : []),
  ];
}

function rowValues(r: ExperimentResult, y: number | undefined, p: number, proba: number[] | undefined): Array<string | number | null> {
  if (isClassificationTask(r.task) && r.labels) {
    const k = r.labels.length;
    const pr = proba ?? [];
    const probs = pr.length === k ? pr : new Array<number | null>(k).fill(null);
    const conf = pr.length === k ? pr.reduce((a, b) => (b > a ? b : a), -Infinity) : null;
    return [y === undefined ? null : r.labels[y] ?? null, r.labels[p] ?? null, ...(probs as Array<number | null>), conf];
  }
  if (r.task === "regression") return [y ?? null, p, y === undefined ? null : y - p];
  return [y ?? null, p];
}

/** Every evaluated row of every split (repeats, folds, validation / test sets). */
export function runPredictionTable(r: ExperimentResult): RunTable {
  const rows: RunTable["rows"] = [];
  const k = r.labels?.length ?? 0;
  for (const s of r.splits) {
    for (const e of s.evals) {
      e.rowIds.forEach((id, i) => rows.push([id, e.name, s.repeat, s.fold, ...rowValues(r, e.yTrue[i], e.predictions[i]!, e.proba && k ? e.proba.slice(i * k, (i + 1) * k) : undefined)]));
    }
  }
  return { columns: header(r, true), rows };
}

/** Out-of-fold predictions (cross-validation, first repeat), one row per input row. */
export function oofPredictionTable(r: ExperimentResult): RunTable | null {
  if (!r.oof) return null;
  const k = r.labels?.length ?? 0;
  const o = r.oof;
  return { columns: header(r, false), rows: o.rowIds.map((id, i) => [id, ...rowValues(r, o.yTrue[i], o.predictions[i]!, o.proba && k ? o.proba.slice(i * k, (i + 1) * k) : undefined)]) };
}

export function runTableToCsv(t: RunTable): string {
  const cell = (v: string | number | null) => (v === null ? "" : typeof v === "number" ? String(v) : /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  return [t.columns.map(cell).join(","), ...t.rows.map((r) => r.map(cell).join(","))].join("\n") + "\n";
}
