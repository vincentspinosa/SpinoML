/**
 * Predictions as columns of a dataset, for what has no held-out target: new rows, and the clusters or
 * anomaly labels of a model trained without a target. (Trainings with a target: `predictionDataset` in
 * training-files.ts, held-out rows only.)
 */
import { createDataset } from "../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { ExperimentResult } from "../evaluation/protocol";
import type { PredictOutput } from "../models/registry";
import type { NewDataPrediction } from "../predictions/predict";

export interface WithPredictions {
  dataset: CanonicalDataset;
  /** The ids of the columns added. */
  outputIds: string[];
}

/** The new columns, renamed ("cluster_2") when the data already has a column of that name. */
export function uniqueNames(ds: CanonicalDataset, columns: ColumnData[]): ColumnData[] {
  const names = new Set(ds.columns.map((c) => c.meta.name));
  return columns.map((c) => {
    let name = c.meta.name;
    for (let k = 2; names.has(name); k++) name = `${c.meta.name}_${k}`;
    names.add(name);
    return name === c.meta.name ? c : { ...c, meta: { ...c.meta, name } };
  });
}

const all = (n: number) => Array.from({ length: n }, () => true);
const float = (id: string, name: string, values: number[]): ColumnData => ({ meta: { id, name, storedType: "Float", identifierLike: false }, valid: values.map((v) => !Number.isNaN(v)), values: values.map((v) => (Number.isNaN(v) ? 0 : v)) });
const integer = (id: string, name: string, values: number[]): ColumnData => ({ meta: { id, name, storedType: "Integer", identifierLike: false }, valid: all(values.length), values: values.map((v) => BigInt(v)) });
const bool = (id: string, name: string, values: boolean[]): ColumnData => ({ meta: { id, name, storedType: "Boolean", identifierLike: false }, valid: all(values.length), values });
const text = (id: string, name: string, values: string[], categories = [...new Set(values)]): ColumnData => ({ meta: { id, name, storedType: "Categorical", identifierLike: false, categories }, valid: all(values.length), values });
/** The predicted classes, with the type of the target's column (true / false, numbers, or texts), so that the two can be compared. */
export function classColumn(id: string, name: string, labels: string[], classes: string[] | undefined, labelType: string | null | undefined): ColumnData {
  if (labelType === "boolean") return bool(id, name, labels.map((l) => l === "true"));
  if (labelType === "number") {
    const values = labels.map(Number);
    return (classes ?? labels).every((l) => Number.isInteger(Number(l))) ? integer(id, name, values) : float(id, name, values);
  }
  return text(id, name, labels, classes);
}

/** One Float column per column of a row-major matrix. */
const matrix = (id: string, names: readonly string[], flat: ArrayLike<number>, n: number): ColumnData[] => names.map((name, k) => float(`${id}:${k}`, name, Array.from({ length: n }, (_, i) => flat[i * names.length + k]!)));

/** Clusters, anomalies and scores as columns. */
function unsupervisedColumns(task: string, o: Pick<PredictOutput, "predictions" | "scores">): ColumnData[] {
  const n = o.predictions.length;
  if (task === "clustering") return [integer("pred:cluster", "cluster", o.predictions)];
  return [bool("pred:anomaly", "anomaly", o.predictions.map((v) => v === -1)), ...(o.scores?.length === n ? [float("pred:score", "anomaly_score", o.scores)] : [])];
}

async function rowsWith(ds: CanonicalDataset, rowIds: readonly string[], columns: ColumnData[], id: string): Promise<WithPredictions> {
  const at = new Map(ds.rowIds.map((rid, i) => [rid, i]));
  const pos = rowIds.map((rid) => at.get(rid)!);
  if (pos.some((p) => p === undefined)) throw new Error("The predictions are not on the rows of these data.");
  const pick = (c: ColumnData): ColumnData => ({ ...c, valid: pos.map((i) => c.valid[i]!), values: pos.map((i) => (c.values as unknown[])[i]) as ColumnData["values"] });
  const extra = uniqueNames(ds, columns);
  const dataset = await createDataset({ id, columns: [...ds.columns.map(pick), ...extra], rowCount: pos.length, rowIds: [...rowIds], parentFingerprint: ds.fingerprint });
  return { dataset, outputIds: extra.map((c) => c.meta.id) };
}

/** A model trained without a target: every row it was fitted or evaluated on, in the data's order. */
export async function unsupervisedDataset(r: ExperimentResult, ds: CanonicalDataset, id: string, evalLabel: Record<string, string> = {}): Promise<WithPredictions> {
  type Set_ = { set: string; rowIds: readonly string[]; out: Pick<PredictOutput, "predictions" | "scores"> };
  const sets: Set_[] = [];
  if (r.final.trainOutput && r.final.trainRowIds) sets.push({ set: "train", rowIds: r.final.trainRowIds, out: r.final.trainOutput });
  for (const s of r.splits) for (const e of s.evals) sets.push({ set: evalLabel[e.name] ?? e.name, rowIds: e.rowIds, out: { ...e, predictions: e.predictions } });
  const rowIds: string[] = [];
  const inSet: string[] = [];
  let columns: ColumnData[] | null = null;
  const seen = new Set<string>();
  for (const s of sets) {
    const n = s.rowIds.length;
    const keep = s.rowIds.flatMap((rid, i) => (seen.has(rid) ? [] : [i]));
    const cols = unsupervisedColumns(r.task, { ...s.out, predictions: s.out.predictions });
    for (const i of keep) {
      seen.add(s.rowIds[i]!);
      rowIds.push(s.rowIds[i]!);
      inSet.push(s.set);
    }
    const kept = cols.map((c) => ({ ...c, valid: keep.map((i) => c.valid[i]!), values: keep.map((i) => (c.values as unknown[])[i]) as ColumnData["values"] }));
    columns = columns ? columns.map((c, k) => ({ ...c, valid: [...c.valid, ...kept[k]!.valid], values: [...(c.values as unknown[]), ...(kept[k]!.values as unknown[])] as ColumnData["values"] })) : kept;
  }
  const at = new Map(ds.rowIds.map((rid, i) => [rid, i]));
  const order = rowIds.map((_, i) => i).sort((a, b) => at.get(rowIds[a]!)! - at.get(rowIds[b]!)!);
  const sorted = [...(columns ?? []), text("pred:set", "prediction_set", inSet)].map((c) => ({ ...c, valid: order.map((i) => c.valid[i]!), values: order.map((i) => (c.values as unknown[])[i]) as ColumnData["values"] }));
  return rowsWith(ds, order.map((i) => rowIds[i]!), sorted, id);
}

/** Predictions on new rows: the rows predicted, as given, and the prediction's columns. */
export async function newPredictionDataset(r: NewDataPrediction, ds: CanonicalDataset, id: string, task: string, target: string, labelType?: string | null): Promise<WithPredictions> {
  const n = r.rowIds.length;
  let columns: ColumnData[];
  if (task === "clustering" || task === "anomaly") {
    columns = unsupervisedColumns(task, { predictions: r.predictions.map(Number), ...(r.scores ? { scores: r.scores } : {}) });
  } else {
    const name = `predicted_${target || "y"}`;
    columns = task === "regression" ? [float("pred:value", name, r.predictions.map(Number))] : [classColumn("pred:label", name, r.predictions.map(String), r.classLabels ? [...r.classLabels] : undefined, labelType)];
    if (r.proba && r.classLabels) columns.push(...matrix("pred:proba", r.classLabels.map((c) => `proba_${c}`), r.proba, n));
  }
  if (r.extrapolation) columns.push(bool("pred:extrapolation", "extrapolation", [...r.extrapolation.flagged]));
  return rowsWith(ds, r.rowIds, columns, id);
}
