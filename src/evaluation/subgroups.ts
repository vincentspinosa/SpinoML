/**
 * Subgroup evaluation (engines plan 7.5, R-G9): the metric report (with confidence intervals)
 * computed separately for each value of a column, on the run's honest predictions (out-of-fold
 * for cross-validation, else the evaluation set of the single split).
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { evaluateMetrics, type EvaluateOptions, type MetricReport } from "../metrics/evaluate";
import type { MetricInput, MetricTask } from "../metrics/registry";
import { isClassificationTask } from "../models/registry";
import type { ExperimentResult } from "./protocol";

export interface SubgroupReport {
  column: string;
  evalSet: string;
  source: "out_of_fold" | "evaluation_set";
  overall: MetricReport;
  groups: Array<{ value: string; n: number; small: boolean; report: MetricReport }>;
  warnings: string[];
}

const cellKey = (c: ColumnData, i: number): string => {
  if (!c.valid[i]) return "(missing)";
  const v = c.values[i];
  return typeof v === "object" && v !== null ? String((v as { epochMs: number }).epochMs) : String(v);
};

export function evaluateBySubgroup(ex: EngineExports, result: ExperimentResult, dataset: CanonicalDataset, column: string, options: EvaluateOptions & { evalSet?: string; minRows?: number; maxGroups?: number } = {}): SubgroupReport {
  const col = dataset.columns.find((c) => c.meta.id === column || c.meta.name === column);
  if (!col) throw new Error(`Column "${column}" not found.`);
  const evalSet = options.evalSet ?? (result.summary.validation ? "validation" : "test");
  let rows: { rowIds: string[]; y: number[]; p: number[]; proba?: number[] };
  let source: SubgroupReport["source"];
  if (result.oof) {
    rows = { rowIds: result.oof.rowIds, y: result.oof.yTrue, p: result.oof.predictions, ...(result.oof.proba ? { proba: result.oof.proba } : {}) };
    source = "out_of_fold";
  } else {
    if (result.splits.length !== 1) throw new Error("Subgroups need out-of-fold predictions or a single evaluation split.");
    const e = result.splits[0]!.evals.find((x) => x.name === evalSet);
    if (!e) throw new Error(`No "${evalSet}" evaluation set in this run.`);
    rows = { rowIds: e.rowIds, y: e.yTrue, p: e.predictions, ...(e.proba ? { proba: e.proba } : {}) };
    source = "evaluation_set";
  }
  if (!rows.y.length) throw new Error("Subgroups need a supervised run with true values.");
  const k = result.labels?.length ?? 0;
  const task: MetricTask = result.task === "regression" ? "regression" : isClassificationTask(result.task) ? (k === 2 ? "binary" : "multiclass") : (() => { throw new Error("Subgroups are for supervised runs."); })();
  const at = new Map(dataset.rowIds.map((id, i) => [id, i]));
  const groupOf = rows.rowIds.map((id) => {
    const i = at.get(id);
    return i === undefined ? "(row not in dataset)" : cellKey(col, i);
  });
  const values = [...new Set(groupOf)].sort((a, b) => (Number.isFinite(Number(a)) && Number.isFinite(Number(b)) ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0));
  const maxGroups = options.maxGroups ?? 50;
  if (values.length > maxGroups) throw new Error(`"${col.meta.name}" has ${values.length} distinct values (more than ${maxGroups}): bin it first (e.g. a discretize step).`);
  const input = (idx: number[]): MetricInput => {
    const m: MetricInput = { task, yTrue: idx.map((i) => rows.y[i]!), yPred: idx.map((i) => rows.p[i]!) };
    if (k) m.k = k;
    if (rows.proba && k) m.proba = idx.flatMap((i) => rows.proba!.slice(i * k, (i + 1) * k));
    return m;
  };
  const all = rows.y.map((_, i) => i);
  const minRows = options.minRows ?? 10;
  const warnings: string[] = [];
  const groups = values.map((v) => {
    const idx = all.filter((i) => groupOf[i] === v);
    const small = idx.length < minRows;
    if (small) warnings.push(`Group "${v}" has only ${idx.length} row(s): its metrics are unreliable.`);
    return { value: v, n: idx.length, small, report: evaluateMetrics(ex, input(idx), { ...options, details: options.details ?? false }) };
  });
  return { column: col.meta.name, evalSet, source, overall: evaluateMetrics(ex, input(all), { ...options, details: options.details ?? false }), groups, warnings };
}
