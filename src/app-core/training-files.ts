/**
 * Train results, kept free of Preact (UI plan U8.3–U8.5): predictions, metrics and introspection
 * as tables and files, and the "predictions as a new dataset" link (test / out-of-fold only).
 */
import { ARTIFACT_FORMAT_VERSION, type MetricsReportFile, type ModelConfigFile, type ModelOutputsFile, type OutputsSet, type TrainingConfigFile } from "../registry/formats";
import type { AlgorithmSpec } from "../models/registry";
import type { ParamValues } from "../core/params";
import type { EvaluationProtocol, ExperimentResult, EvalSetOutcome } from "../evaluation/protocol";
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import { createDataset } from "../dataset/canonical";
import { isClassificationTask } from "../models/registry";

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

/** The metrics report file (MVP plan 2.1, D14): every summary and every split's metrics. */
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
 * The model outputs file (MVP plan 2.1): per evaluated set the row ids, true values, predictions
 * and probabilities / decision scores — what the model charts of Visualize Data read.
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

export interface IntroTable {
  columns: string[];
  rows: Array<{ name: string; values: string[] }>;
}

/**
 * Introspection as tables: values per feature (objects keyed by feature name, or arrays in
 * feature order) side by side; an inference table (terms with coefficient, standard error, t,
 * p-value, confidence interval) when the model has one; the rest as single values and notes.
 */
export function introspectionTables(r: ExperimentResult): { perFeature: IntroTable | null; inference: IntroTable | null; scalars: Array<[string, string]> } {
  const intro = r.final.introspection;
  if (!intro) return { perFeature: null, inference: null, scalars: [] };
  const names = r.featureNames;
  const fmt = (v: unknown): string =>
    typeof v === "number" ? (Number.isInteger(v) ? String(v) : Math.abs(v) < 1e-4 && v !== 0 ? v.toExponential(3) : v.toPrecision(5)) : typeof v === "bigint" ? v.toString() : v === null || v === undefined ? "—" : Array.isArray(v) ? `[${v.slice(0, 6).map(fmt).join(", ")}${v.length > 6 ? ", …" : ""}]` : typeof v === "object" ? "{…}" : String(v);
  const cols: string[] = [];
  const data: Array<(i: number) => unknown> = [];
  const scalars: Array<[string, string]> = [];
  let inference: IntroTable | null = null;
  for (const [k, v] of Object.entries(intro)) {
    if (Array.isArray(v) && v.length === names.length && names.length > 0 && v.every((x) => typeof x === "number" || x === null)) {
      cols.push(k);
      data.push((i) => v[i]);
    } else if (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length && Object.keys(v).every((x) => names.includes(x)) && Object.values(v).every((x) => typeof x === "number" || x === null)) {
      cols.push(k);
      data.push((i) => (v as Record<string, unknown>)[names[i]!]);
    } else if (v && typeof v === "object" && Array.isArray((v as { terms?: unknown }).terms)) {
      const o = v as Record<string, unknown>;
      const terms = o.terms as string[];
      const keys = Object.keys(o).filter((x) => x !== "terms" && Array.isArray(o[x]) && (o[x] as unknown[]).length === terms.length);
      inference = { columns: keys, rows: terms.map((tm, i) => ({ name: tm, values: keys.map((x) => fmt((o[x] as unknown[])[i])) })) };
    } else scalars.push([k, fmt(v)]);
  }
  const perFeature = cols.length ? { columns: cols, rows: names.map((f, i) => ({ name: f, values: data.map((g) => fmt(g(i))) })) } : null;
  return { perFeature, inference, scalars };
}

/**
 * The held-out rows of the training dataset with the model's predictions as new columns (audit
 * 5.2.6): only test / out-of-fold predictions (never predictions on rows the model learned from).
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
    ? { meta: { id: "pred:label", name: `predicted_${target}`, storedType: "Categorical", identifierLike: false, categories: r.labels ?? [] }, valid: rows.map(() => true), values: rows.map((x) => labelOf(r, x.pred)) }
    : { meta: { id: "pred:value", name: `predicted_${target}`, storedType: "Float", identifierLike: false }, valid: rows.map((x) => Number.isFinite(x.pred)), values: rows.map((x) => x.pred) };
  const setCol: ColumnData = { meta: { id: "pred:set", name: "prediction_set", storedType: "Categorical", identifierLike: false, categories: [...new Set(rows.map((x) => x.set))] }, valid: rows.map(() => true), values: rows.map((x) => x.set) };
  const probaCols: ColumnData[] = cls && rows.some((x) => x.proba) ? (r.labels ?? []).map((l, c) => ({ meta: { id: `pred:proba:${c}`, name: `proba_${l}`, storedType: "Float" as const, identifierLike: false }, valid: rows.map((x) => !!x.proba), values: rows.map((x) => x.proba?.[c] ?? 0) })) : [];
  const extra = [predCol, ...probaCols, setCol];
  const dataset = await createDataset({ id, columns: [...ds.columns.map(pick), ...extra], rowCount: rows.length, rowIds: rows.map((x) => ds.rowIds[x.idx]!), parentFingerprint: ds.fingerprint });
  return { dataset, outputIds: extra.map((c) => c.meta.id) };
}

// ── Configuration files (Create Model, Train a Model) ───────────────────

/** What the two configuration files record: the model and the training choices, by column NAME. */
export interface TrainingChoices {
  algorithm: AlgorithmSpec | null;
  /** The algorithm's settings in force. */
  params: ParamValues;
  /** "auto" or the user's task. */
  task: "auto" | "regression" | "classification";
  /** The training dataset (null: Model Creation without data). */
  dataset: CanonicalDataset | null;
  datasetName: string | null;
  targetId: string | null;
  featureIds: readonly string[];
  protocol: EvaluationProtocol;
  validation: { mode: "split" } | { mode: "dataset"; datasetName: string | null };
  answer: string | null;
  seed: string;
  checkpointEveryEpochs: number;
  search: { strategy: "grid" | "random"; iterations: number; metric: string; spaces: Record<string, unknown> };
}

const plainOf = (v: unknown) => JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x))) as Record<string, unknown>;

/** Create Model › Download (`spinoml-model-config`); null without an algorithm. */
export function modelConfigFileCore(c: TrainingChoices, createdAt: string = new Date().toISOString()): ModelConfigFile | null {
  const a = c.algorithm;
  if (!a) return null;
  const d = c.dataset;
  const nameOf = (id: string) => d?.columns.find((x) => x.meta.id === id)?.meta.name ?? id;
  return {
    format: "spinoml-model-config",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    algorithmId: a.id,
    algorithmVersion: a.version,
    algorithmLabel: a.label,
    params: plainOf(c.params),
    task: c.task,
    // Model Creation needs no dataset: then no target, features or validation are recorded.
    target: d && c.targetId ? nameOf(c.targetId) : null,
    features: d ? c.featureIds.map(nameOf) : [],
    protocol: d ? ({ ...c.protocol } as Record<string, unknown>) : {},
    validation: c.validation,
    ...(c.answer ? { answer: c.answer } : {}),
    createdAt,
  };
}

/** Train a Model › Download Training Configuration (`spinoml-training-config`); null without a dataset. */
export function trainingConfigFileCore(c: TrainingChoices, createdAt: string = new Date().toISOString()): TrainingConfigFile | null {
  const d = c.dataset;
  if (!d) return null;
  const nameOf = (id: string) => d.columns.find((x) => x.meta.id === id)?.meta.name ?? id;
  const a = c.algorithm;
  return {
    format: "spinoml-training-config",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    model: a ? { algorithmId: a.id, algorithmLabel: a.label } : null,
    datasetName: c.datasetName ?? "",
    target: c.targetId ? nameOf(c.targetId) : null,
    task: c.task,
    ...(c.answer ? { answer: c.answer } : {}),
    features: c.featureIds.map(nameOf),
    validation: c.validation,
    protocol: { ...c.protocol } as Record<string, unknown>,
    seed: c.seed,
    checkpointEveryEpochs: c.checkpointEveryEpochs,
    search: c.search,
    createdAt,
  };
}

/** Column ids for names (configuration files record names); the names not in the dataset. */
export function idsForNames(ds: CanonicalDataset | null, names: readonly string[]): { ids: Array<string | null>; missing: string[] } {
  const ids = names.map((n) => ds?.columns.find((c) => c.meta.name === n)?.meta.id ?? null);
  return { ids, missing: names.filter((_, i) => ids[i] === null) };
}
