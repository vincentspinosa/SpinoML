/**
 * The files of a training: its predictions, metrics and introspection as tables and files, and its
 * held-out predictions as a dataset (test / out-of-fold only).
 */
import { ARTIFACT_FORMAT_VERSION, type MetricsReportFile, type ModelConfigFile, type ModelOutputsFile, type OutputsSet, type TrainingConfigFile } from "../registry/formats";
import type { AlgorithmSpec } from "../models/registry";
import type { ParamValues } from "../core/params";
import type { EvaluationProtocol, ExperimentResult, EvalSetOutcome } from "../evaluation/protocol";
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import { createDataset } from "../dataset/canonical";
import { isClassificationTask } from "../models/registry";
import { classColumn, uniqueNames } from "./prediction-dataset";

/** Label of a class id (classification), or the number as text. */
export function labelOf(r: ExperimentResult, v: number): string {
  if (r.labels && isClassificationTask(r.task)) return r.labels[v] ?? String(v);
  return Number.isFinite(v) ? String(v) : "";
}

export interface PredictionRows {
  /** "test", "validation", "fold 1"…, or "out-of-fold". */
  set: string;
  rowIds: string[];
  yTrue: number[];
  predictions: number[];
  proba?: number[];
}

/** Held-out predictions: out-of-fold for a cross-validation, else every evaluation set of every split. */
export function heldOutPredictions(r: ExperimentResult, evalLabel: Record<string, string> = {}): PredictionRows[] {
  if (r.oof) return [{ set: "out-of-fold", rowIds: r.oof.rowIds, yTrue: r.oof.yTrue, predictions: r.oof.predictions, ...(r.oof.proba ? { proba: r.oof.proba } : {}) }];
  const many = r.splits.length > 1;
  return r.splits.flatMap((s) =>
    s.evals.map((e: EvalSetOutcome) => ({
      set: `${evalLabel[e.name] ?? e.name}${many ? ` (repeat ${s.repeat + 1}, fold ${s.fold + 1})` : ""}`,
      rowIds: e.rowIds,
      yTrue: e.yTrue,
      predictions: e.predictions,
      ...(e.proba ? { proba: e.proba } : {}),
    })),
  );
}

function q(s: string): string {
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function predictionsCsv(r: ExperimentResult, evalLabel: Record<string, string> = {}): string {
  const sets = heldOutPredictions(r, evalLabel);
  const k = r.labels?.length ?? 0;
  const withProba = isClassificationTask(r.task) && sets.some((s) => s.proba && s.proba.length === s.rowIds.length * k);
  const head = ["row_id", "set", `true_${r.targetName ?? "y"}`, `predicted_${r.targetName ?? "y"}`, ...(withProba ? r.labels!.map((l) => `proba_${l}`) : [])];
  const lines = [head.map(q).join(",")];
  for (const s of sets) {
    s.rowIds.forEach((id, i) => {
      const row = [id, s.set, labelOf(r, s.yTrue[i]!), labelOf(r, s.predictions[i]!)];
      if (withProba) for (let c = 0; c < k; c++) row.push(s.proba ? String(s.proba[i * k + c]) : "");
      lines.push(row.map(q).join(","));
    });
  }
  return lines.join("\n") + "\n";
}

export function metricsCsv(r: ExperimentResult, evalLabel: Record<string, string> = {}): string {
  const lines = ["set,metric,mean,std,min,max,n,baseline_mean"];
  for (const [set, ms] of Object.entries(r.summary)) {
    for (const [m, s] of Object.entries(ms)) {
      const b = r.baselineSummary[set]?.[m];
      lines.push([evalLabel[set] ?? set, m, s.mean ?? "", s.std ?? "", s.min ?? "", s.max ?? "", s.n, b?.mean ?? ""].map((x) => q(String(x))).join(","));
    }
  }
  return lines.join("\n") + "\n";
}

/** The metrics report file: every summary and every split's metrics. */
export function metricsReportFile(r: ExperimentResult, evalLabel: Record<string, string> = {}): MetricsReportFile {
  const plain = (v: unknown) => JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x))) as unknown;
  return {
    format: "spinoml-metrics-report",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    algorithmId: r.algorithmId,
    task: r.task,
    protocol: plain(r.protocol),
    datasetFingerprint: r.datasetFingerprint,
    evalSetNames: evalLabel,
    summary: plain(r.summary),
    baselineSummary: plain(r.baselineSummary),
    splits: plain(r.splits.map((s) => ({ repeat: s.repeat, fold: s.fold, nTrain: s.nTrain, trainMetrics: s.trainMetrics, evals: s.evals.map((e) => ({ name: e.name, n: e.rowIds.length, metrics: e.metrics, baselineMetrics: e.baselineMetrics })), converged: s.converged, nIter: s.nIter, fitMs: s.fitMs }))) as unknown[],
    warnings: r.warnings,
    status: { state: "finished" },
  };
}

export function metricsJson(r: ExperimentResult, evalLabel: Record<string, string> = {}): string {
  return JSON.stringify(metricsReportFile(r, evalLabel), null, 2);
}

/**
 * The model outputs file: per evaluated set the row ids, true values, predictions
 * and probabilities / decision scores — what the model charts read.
 */
export function outputsFile(r: ExperimentResult, evalLabel: Record<string, string> = {}): ModelOutputsFile {
  const sets: OutputsSet[] = [];
  if (r.oof) sets.push({ name: "out-of-fold", rowIds: r.oof.rowIds, yTrue: r.oof.yTrue, predictions: r.oof.predictions, ...(r.oof.proba ? { proba: r.oof.proba } : {}) });
  const many = r.splits.length > 1;
  for (const s of r.splits) {
    for (const e of s.evals) {
      const ev = e as typeof e & { decision?: number[] };
      sets.push({
        name: `${evalLabel[e.name] ?? e.name}${many ? ` (repeat ${s.repeat + 1}, fold ${s.fold + 1})` : ""}`,
        rowIds: e.rowIds,
        yTrue: e.yTrue,
        predictions: e.predictions,
        ...(e.proba ? { proba: e.proba } : {}),
        ...(ev.decision ? { decision: ev.decision } : {}),
      });
    }
  }
  return {
    format: "spinoml-model-outputs",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    algorithmId: r.algorithmId,
    task: r.task,
    targetName: r.targetName,
    labels: r.labels,
    labelType: r.labelType,
    datasetFingerprint: r.datasetFingerprint,
    sets,
  };
}

/**
 * The held-out rows of the training dataset with the model's predictions as new columns:
 * only test / out-of-fold predictions (never predictions on rows the model learned from).
 * The new columns get the role "exclude", so no rule picks them as features.
 */
export async function predictionDataset(r: ExperimentResult, ds: CanonicalDataset, id: string, evalLabel: Record<string, string> = {}): Promise<{ dataset: CanonicalDataset; outputIds: string[] }> {
  const sets = heldOutPredictions(r, evalLabel);
  const pos = new Map(ds.rowIds.map((rid, i) => [rid, i]));
  const rows: Array<{ idx: number; set: string; pred: number; proba: number[] | null }> = [];
  const k = r.labels?.length ?? 0;
  const seen = new Set<string>();
  for (const s of sets) {
    s.rowIds.forEach((rid, i) => {
      const idx = pos.get(rid);
      if (idx === undefined || seen.has(rid)) return;
      seen.add(rid);
      rows.push({ idx, set: s.set, pred: s.predictions[i]!, proba: s.proba && k && s.proba.length === s.rowIds.length * k ? Array.from({ length: k }, (_, c) => s.proba![i * k + c]!) : null });
    });
  }
  const pick = (c: ColumnData): ColumnData => ({ ...c, valid: rows.map((x) => c.valid[x.idx]!), values: rows.map((x) => (c.values as unknown[])[x.idx]) as ColumnData["values"] });
  const target = r.targetName ?? "y";
  const cls = isClassificationTask(r.task);
  const predCol: ColumnData = cls
    ? classColumn("pred:label", `predicted_${target}`, rows.map((x) => labelOf(r, x.pred)), r.labels ?? undefined, r.labelType)
    : { meta: { id: "pred:value", name: `predicted_${target}`, storedType: "Float", identifierLike: false }, valid: rows.map((x) => Number.isFinite(x.pred)), values: rows.map((x) => x.pred) };
  const setCol: ColumnData = { meta: { id: "pred:set", name: "prediction_set", storedType: "Categorical", identifierLike: false, categories: [...new Set(rows.map((x) => x.set))] }, valid: rows.map(() => true), values: rows.map((x) => x.set) };
  const probaCols: ColumnData[] = cls && rows.some((x) => x.proba) ? (r.labels ?? []).map((l, c) => ({ meta: { id: `pred:proba:${c}`, name: `proba_${l}`, storedType: "Float" as const, identifierLike: false }, valid: rows.map((x) => !!x.proba), values: rows.map((x) => x.proba?.[c] ?? 0) })) : [];
  const extra = uniqueNames(ds, [predCol, ...probaCols, setCol]);
  const dataset = await createDataset({ id, columns: [...ds.columns.map(pick), ...extra], rowCount: rows.length, rowIds: rows.map((x) => ds.rowIds[x.idx]!), parentFingerprint: ds.fingerprint });
  return { dataset, outputIds: extra.map((c) => c.meta.id) };
}

// ── Configuration files (model, training) ───────────────────

/** What a training did with a model: the training configuration records it, by column NAME. */
export interface TrainingChoices {
  algorithm: AlgorithmSpec;
  /** The algorithm's settings in force. */
  params: ParamValues;
  /** "auto" or the task that was given. */
  task: "auto" | "regression" | "classification";
  dataset: CanonicalDataset;
  datasetName: string;
  targetId: string | null;
  featureIds: readonly string[];
  protocol: EvaluationProtocol;
  validation: TrainingConfigFile["validation"];
  seed: string;
  /** Columns that weigh, group, order or stratify the rows: they are neither the target nor features. */
  roles: Readonly<Record<string, string>>;
  /** The script of the training (a script file's object). */
  script: Record<string, unknown> | null;
}

/** The roles that say how the rows are used. */
export const ROW_ROLES: readonly string[] = ["weight", "group", "time", "stratify"];

/** A protocol with the names of its columns: an id belongs to one dataset. */
const namedProtocol = (p: EvaluationProtocol, nameOf: (id: string) => string): Record<string, unknown> => ({ ...p, ...(p.groupColumn ? { groupColumn: nameOf(p.groupColumn) } : {}), ...(p.timeColumn ? { timeColumn: nameOf(p.timeColumn) } : {}) });

const plainOf = (v: unknown) => JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x))) as Record<string, unknown>;

/** The model configuration (`spinoml-model-config`): an algorithm and its settings. */
export function modelConfigFileCore(a: AlgorithmSpec, params: ParamValues, createdAt: string = new Date().toISOString()): ModelConfigFile {
  return {
    format: "spinoml-model-config",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    algorithmId: a.id,
    algorithmVersion: a.version,
    algorithmLabel: a.label,
    params: plainOf(params),
    createdAt,
  };
}

/** The training configuration (`spinoml-training-config`). */
export function trainingConfigFileCore(c: TrainingChoices, createdAt: string = new Date().toISOString()): TrainingConfigFile {
  const nameOf = (id: string) => c.dataset.columns.find((x) => x.meta.id === id)?.meta.name ?? id;
  return {
    format: "spinoml-training-config",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    model: { algorithmId: c.algorithm.id, algorithmLabel: c.algorithm.label, params: plainOf(c.params) },
    datasetName: c.datasetName,
    target: c.targetId ? nameOf(c.targetId) : null,
    task: c.task,
    features: c.featureIds.map(nameOf),
    validation: c.validation,
    protocol: namedProtocol(c.protocol, nameOf),
    roles: Object.fromEntries(Object.entries(c.roles).filter(([, r]) => ROW_ROLES.includes(r)).map(([id, r]) => [nameOf(id), r])),
    ...(c.script ? { script: c.script } : {}),
    seed: c.seed,
    createdAt,
  };
}
