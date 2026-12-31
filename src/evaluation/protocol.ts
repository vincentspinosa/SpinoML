/**
 * Evaluation protocol. One entry point,
 * `runExperiment`: for every split of the protocol it fits the preprocessing
 * pipeline AND the model on the training part only, then scores the held-out
 * part. Baselines are scored on the same splits.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { ParamValues } from "../core/params";
import { serializeParams } from "../core/params";
import type { Pipeline, Partitions } from "../pipeline/spec";
import type { FittedPipeline } from "../pipeline/fitted";
import type { CheckFinding } from "../pipeline/checks";
import { contaminationCheck, leakageWarnings } from "../pipeline/checks";
import { signsOfValidation } from "../pipeline/evidence";
import { namedIn } from "../pipeline/fitted";
import { PipelineRunError, runPipeline } from "../pipeline/executor";
import { getOperation, hasOperation } from "../pipeline/registry";
import "../pipeline/ops";
import type { RoleMap } from "../dataset/roles";
import "../models/specs";
import { defaultTask, getAlgorithm, isClassificationTask, resolveAlgorithmParams, type AlgorithmSpec, type PredictOutput, type ResolvedTask } from "../models/registry";
import { buildX } from "../training/matrix";
import { apiMean, apiSampleStd } from "../preprocessing/ops/agg-wasm";
import { splitTemporal, splitTrainTest, splitTrainValTest } from "../preprocessing/splits/partition";
import { groupKFold, kFold, stratifiedKFold, timeSeriesSplit } from "../preprocessing/splits/cv";
import { classificationMetrics, regressionMetrics, type MetricValues } from "./basic-metrics";
import { permutationImportance, type Scoring } from "../models/selection";
import { CancelledError, type FitProgress, type ResumeSession } from "../core/progress";
import { fitTrainingProfile, type TrainingProfile } from "../engine/profile-api";
import { freeAfterStep, withArenaScope } from "../engine/memory";
import { knownAnswerMetrics, trainingDiagnostics, withoutTargetMetrics, type ModelDiagnostics } from "./diagnostics";

export type ProtocolKind =
  | "holdout"
  | "train_val_test"
  | "kfold"
  | "repeated_kfold"
  | "stratified_kfold"
  | "group_kfold"
  
  
  | "temporal"
  | "time_series_cv"
  | "predefined"
  | "none";

export interface EvaluationProtocol {
  kind: ProtocolKind;
  /** holdout / temporal: test share (default 0.2). train_val_test: validation and test shares (0.15 / 0.15). */
  test?: number;
  validation?: number;
  nFolds?: number;
  nRepeats?: number;
  /** holdout / train_val_test: stratify by the stratify-role column, else the target (classification). */
  stratify?: boolean;
  shuffle?: boolean;
  /** Defaults: the column with role "group" / "time". */
  groupColumn?: string;
  timeColumn?: string;
  seed?: bigint | string | number;
  /** Cross-validation: refit the final model on all rows (default true). */
  refit?: boolean;
  /** predefined: explicit splits by row id (nested cross-validation, external folds). */
  splits?: Array<{ train: string[]; test: string[] }>;
}

export interface ExperimentInput {
  dataset: CanonicalDataset;
  roles: RoleMap;
  /** Preprocessing script WITHOUT a split step; refitted inside every training part. */
  pipeline?: Pipeline | null;
  datasets?: ReadonlyMap<string, CanonicalDataset>;
  /** Clustering, anomaly detection: a column (id) with the known answer. The model never sees it: only the metrics do. */
  truthId?: string;
  /** True when this dataset version was produced by steps fitted without a holdout (for exploration, not to measure a model). */
  explorationFit?: boolean;
  /** The evaluation rows come from another dataset than the training rows: its name. */
  validationName?: string;
}

export interface ExperimentConfig {
  algorithmId: string;
  params?: ParamValues;
  /** auto: from the target type (categorical → classification). */
  task?: "auto" | "regression" | "classification";
  protocol: EvaluationProtocol;
  /** Score the dummy baselines on the same splits (default true). */
  baselines?: boolean;
  /**
   * Permutation importance of each feature on every split's first evaluation set (the training
   * rows for the "none" protocol): score drop when the feature's values are shuffled (sklearn
   * permutation_importance). Supervised tasks only.
   */
  permutationImportance?: { nRepeats?: number; scoring?: Scoring; seed?: bigint | number | string } | null;
}

export interface ExperimentContext {
  /**
   * stage "fit" / "refit" / "done": done and total count model fits. stage "pipeline": a script
   * step (done = step index). stage "model": inside one fit (trees, stages or epochs).
   */
  onProgress?: (p: { stage: string; done: number; total: number; label?: string; /** stage "model": loss history so far (MLP). */ loss?: number[] }) => void;
  isCancelled?: () => boolean;
  /** Pause / resume of the MLP fits of this run (checkpoints). */
  resume?: ResumeSession;
}

export class ExperimentCancelledError extends CancelledError {
  constructor() {
    super("Experiment cancelled.");
    this.name = "ExperimentCancelledError";
  }
}

export interface EvalSetOutcome {
  name: string;
  rowIds: string[];
  /** Regression values, or global class ids (see `labels`). */
  yTrue: number[];
  predictions: number[];
  proba?: number[];
  decision?: number[];
  scores?: number[];
  metrics: MetricValues;
  baselineMetrics: MetricValues;
}

export interface SplitOutcome {
  repeat: number;
  fold: number;
  nTrain: number;
  trainMetrics: MetricValues;
  evals: EvalSetOutcome[];
  converged: boolean | null;
  nIter: number | null;
  warnings: string[];
  fitMs: number;
}

export interface MetricSummary {
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  n: number;
}

export interface ExperimentResult {
  algorithmId: string;
  algorithmVersion: number;
  params: Record<string, unknown>;
  task: ResolvedTask;
  protocol: EvaluationProtocol & { seed: string };
  featureNames: string[];
  targetName: string | null;
  /** Classification: label of each class id, as text, with the original type. */
  labels: string[] | null;
  labelType: "number" | "string" | "boolean" | null;
  splits: SplitOutcome[];
  /** Out-of-fold predictions (first repeat of a cross-validation), aligned to input rows. */
  oof: { rowIds: string[]; yTrue: number[]; predictions: number[]; proba?: number[] } | null;
  summary: Record<string, Record<string, MetricSummary>>;
  baselineSummary: Record<string, Record<string, MetricSummary>>;
  final: {
    state: Record<string, unknown>;
    introspection: Record<string, unknown> | null;
    fittedPipeline: FittedPipeline | null;
    converged: boolean | null;
    nTrainRows: number;
    trainOutput: PredictOutput | null;
    /** The rows the final model was fitted on, in the order of `trainOutput`. */
    trainRowIds?: string[];
    /** Ranges and Mahalanobis reference of the final model's training inputs. */
    trainingProfile: TrainingProfile | null;
    /** Chart diagnostics of the final model on its training rows. */
    diagnostics?: ModelDiagnostics | null;
  };
  datasetFingerprint: string;
  warnings: string[];
  checks: CheckFinding[];
  timings: { totalMs: number };
  /** Requested permutation importance: per split, and mean / std of the split means. */
  permutationImportance?: {
    evalSet: string;
    scoring: Scoring;
    nRepeats: number;
    features: string[];
    perSplit: Array<{ repeat: number; fold: number; baseline: number; mean: number[]; std: number[] }>;
    mean: number[];
    stdAcrossSplits: number[] | null;
  };
}

// ── helpers ──────────────────────────────────────────────────────────────

interface PlannedSplit {
  repeat: number;
  fold: number;
  fit: number[];
  evals: Array<{ name: string; rows: number[] }>;
}

function columnOfRole(ds: CanonicalDataset, roles: RoleMap, role: string): ColumnData | null {
  const cols = ds.columns.filter((c) => roles[c.meta.id] === role);
  if (cols.length > 1) throw new Error(`More than one column has the role "${role}".`);
  return cols[0] ?? null;
}

const cellKey = (c: ColumnData, i: number): string => {
  const v = c.values[i];
  return typeof v === "object" && v !== null ? String((v as { epochMs: number }).epochMs) : String(v);
};

function planSplits(ex: EngineExports, ds: CanonicalDataset, roles: RoleMap, p: EvaluationProtocol, seed: bigint, stratifyRef: string | null): PlannedSplit[] {
  const all = ds.rowIds.map((_, i) => i);
  const group = () => p.groupColumn ?? columnOfRole(ds, roles, "group")?.meta.id ?? (() => { throw new Error("This protocol needs a group column (role group)."); })();
  const time = () => p.timeColumn ?? columnOfRole(ds, roles, "time")?.meta.id ?? (() => { throw new Error("This protocol needs a time column (role time)."); })();
  const fromCv = (cv: { folds: Array<{ repeat: number; fold: number; trainIndices: number[]; testIndices: number[] }> }) =>
    cv.folds.map((f) => ({ repeat: f.repeat, fold: f.fold, fit: f.trainIndices, evals: [{ name: "test", rows: f.testIndices }] }));
  const part = (r: { partitions: Array<{ name: string; rowIndices: number[] }> }) => {
    const get = (n: string) => r.partitions.find((x) => x.name === n)?.rowIndices ?? [];
    const evals = ["validation", "test"].filter((n) => r.partitions.some((x) => x.name === n)).map((n) => ({ name: n, rows: get(n) }));
    return [{ repeat: 0, fold: 0, fit: get("train"), evals }];
  };
  const shuffle = p.shuffle ?? true;
  const nFolds = p.nFolds ?? 5;
  switch (p.kind) {
    case "none":
      return [{ repeat: 0, fold: 0, fit: all, evals: [] }];
    case "holdout": {
      const test = p.test ?? 0.2;
      return part(splitTrainTest(ex, ds, { train: 1 - test, test, seed, shuffle, stratifyColumn: p.stratify ? stratifyRef : null }));
    }
    case "train_val_test": {
      const v = p.validation ?? 0.15;
      const t = p.test ?? 0.15;
      return part(splitTrainValTest(ex, ds, { train: 1 - v - t, validation: v, test: t, seed, shuffle, stratifyColumn: p.stratify ? stratifyRef : null }));
    }
    case "temporal": {
      const test = p.test ?? 0.2;
      return part(splitTemporal(ds, time(), { mode: "train_test", train: 1 - test, test, seed }));
    }
    case "kfold":
      return fromCv(kFold(ex, ds, { nFolds, nRepeats: 1, seed, shuffle }));
    case "repeated_kfold":
      return fromCv(kFold(ex, ds, { nFolds, nRepeats: p.nRepeats ?? 3, seed, shuffle: true }));
    case "stratified_kfold":
      if (!stratifyRef) throw new Error("Stratified K-fold needs a classification target or a stratify column.");
      return fromCv(stratifiedKFold(ex, ds, { nFolds, nRepeats: p.nRepeats ?? 1, seed, shuffle, stratifyColumn: stratifyRef }));
    case "group_kfold":
      return fromCv(groupKFold(ex, ds, { nFolds, nRepeats: 1, seed, shuffle: p.shuffle ?? false, groupColumn: group() }));
    case "time_series_cv":
      return fromCv(timeSeriesSplit(ds, { nFolds, timeColumn: time() }));
    case "predefined": {
      if (!p.splits?.length) throw new Error("The predefined protocol needs at least one split.");
      const at = new Map(ds.rowIds.map((id, i) => [id, i]));
      const idx = (ids: string[]) =>
        ids.map((id) => {
          const i = at.get(id);
          if (i === undefined) throw new Error(`Row ${id} of a predefined split is not in the dataset.`);
          return i;
        });
      return p.splits.map((sp, f) => ({ repeat: 0, fold: f, fit: idx(sp.train), evals: [{ name: "test", rows: idx(sp.test) }] }));
    }
  }
}

/**
 * The rows that a training uses. One without a target teaches nothing and cannot be scored: it is in no part, as if it had
 * been left out of the file. It stays in the data for the rows after it (a lag), and when a step of the script works
 * on the target (it can fill it). Null: every row.
 */
function usedRows(target: ColumnData | null, pipeline: Pipeline | null | undefined): number[] | null {
  if (!target || target.valid.every(Boolean)) return null;
  const named = namedIn(pipeline?.steps.filter((s) => s.enabled !== false).map((s) => [s.columns.explicit, s.params]) ?? []);
  return named.has(target.meta.id) || named.has(target.meta.name) ? null : target.valid.flatMap((ok, i) => (ok ? [i] : []));
}

/** The splits of a protocol on some of the rows (null: all of them). */
function planOn(ex: EngineExports, ds: CanonicalDataset, roles: RoleMap, p: EvaluationProtocol, seed: bigint, stratifyRef: string | null, rows: number[] | null): PlannedSplit[] {
  if (!rows) return planSplits(ex, ds, roles, p, seed, stratifyRef);
  if (p.kind === "predefined") {
    const used = new Set(rows);
    const kept = (list: number[]) => list.filter((i) => used.has(i));
    return planSplits(ex, ds, roles, p, seed, stratifyRef).map((s) => ({ ...s, fit: kept(s.fit), evals: s.evals.map((e) => ({ ...e, rows: kept(e.rows) })) }));
  }
  const view: CanonicalDataset = { ...ds, rowIds: rows.map((i) => ds.rowIds[i]!), columns: ds.columns.map((c) => ({ ...c, valid: rows.map((i) => c.valid[i]!), values: rows.map((i) => c.values[i]!) as ColumnData["values"] })) };
  const back = (list: number[]) => list.map((i) => rows[i]!);
  return planSplits(ex, view, roles, p, seed, stratifyRef).map((s) => ({ ...s, fit: back(s.fit), evals: s.evals.map((e) => ({ ...e, rows: back(e.rows) })) }));
}

function summarize(ex: EngineExports, rows: MetricValues[]): Record<string, MetricSummary> {
  const names = new Set(rows.flatMap((r) => Object.keys(r)));
  const out: Record<string, MetricSummary> = {};
  for (const n of names) {
    const v = rows.map((r) => r[n]).filter((x): x is number => typeof x === "number" && Number.isFinite(x));
    if (!v.length) {
      out[n] = { mean: null, std: null, min: null, max: null, n: 0 };
      continue;
    }
    const sorted = [...v].sort((a, b) => a - b);
    out[n] = { mean: apiMean(ex, v), std: v.length >= 2 ? apiSampleStd(ex, v) : null, min: sorted[0]!, max: sorted[sorted.length - 1]!, n: v.length };
  }
  return out;
}

function pipelineHasFamily(pipeline: Pipeline | null | undefined, family: string): boolean {
  return !!pipeline?.steps.some((s) => s.enabled !== false && hasOperation(s.opId) && getOperation(s.opId).family === family);
}

/**
 * The splits a protocol makes on this input (row indices), as runExperiment plans them: used by
 * nested cross-validation for the outer loop.
 */
export function planExperimentSplits(ex: EngineExports, input: ExperimentInput, config: ExperimentConfig): Array<{ repeat: number; fold: number; train: number[]; test: number[] }> {
  const ds = input.dataset;
  const spec = getAlgorithm(config.algorithmId);
  const targetCol = spec.needsTarget ? columnOfRole(ds, input.roles, "target") : null;
  const numeric = !!targetCol && ["Integer", "Float"].includes(targetCol.meta.storedType);
  const classification = !!targetCol && (config.task === "classification" || (config.task !== "regression" && (!numeric || spec.family === "classification")));
  const stratifyCol = columnOfRole(ds, input.roles, "stratify") ?? (classification ? targetCol : null);
  return planOn(ex, ds, input.roles, config.protocol, BigInt(config.protocol.seed ?? 0), stratifyCol?.meta.id ?? null, usedRows(targetCol, input.pipeline)).map((p) => ({
    repeat: p.repeat,
    fold: p.fold,
    train: p.fit,
    test: p.evals.flatMap((e) => e.rows),
  }));
}

// ── main ─────────────────────────────────────────────────────────────────

export async function runExperiment(ex: EngineExports, input: ExperimentInput, config: ExperimentConfig, ctx: ExperimentContext = {}): Promise<ExperimentResult> {
  // Engine buffers of the run are freed when it ends (results are JS arrays).
  return withArenaScope(ex, () => runExperimentScoped(ex, input, config, ctx));
}

async function runExperimentScoped(ex: EngineExports, input: ExperimentInput, config: ExperimentConfig, ctx: ExperimentContext): Promise<ExperimentResult> {
  const t0 = performance.now();
  if (input.explorationFit) {
    throw new Error("This dataset version was produced by preprocessing fitted on all rows (exploration). Evaluate on the raw data with the script, so that preprocessing is refitted inside each training part.");
  }
  const pipeline = input.pipeline && input.pipeline.steps.length ? input.pipeline : null;
  if (pipeline?.steps.some((s) => s.enabled !== false && hasOperation(s.opId) && getOperation(s.opId).kind === "split")) {
    throw new Error("The evaluation protocol defines the split: remove the split step from the script.");
  }
  const spec = getAlgorithm(config.algorithmId);
  const params = resolveAlgorithmParams(spec, config.params ?? {});
  const protocol = config.protocol;
  const seed = BigInt(protocol.seed ?? 0);
  const supervised = spec.needsTarget;
  const ds = input.dataset;
  const warnings: string[] = [];
  const checks: CheckFinding[] = [];
  const cancelled = () => {
    if (ctx.isCancelled?.()) throw new ExperimentCancelledError();
  };

  if (!supervised && !["none", "holdout"].includes(protocol.kind)) {
    throw new Error(`${spec.label} is unsupervised: use the "none" protocol (fit on all rows) or a hold-out.`);
  }

  // Target, task, labels (from the raw dataset: every row's label is known).
  const targetCol = supervised ? columnOfRole(ds, input.roles, "target") : null;
  if (supervised && !targetCol) throw new Error(`${spec.label} needs a target column (role target).`);
  const targetKind: "categorical" | "numeric" = targetCol && ["Integer", "Float"].includes(targetCol.meta.storedType) ? "numeric" : "categorical";
  let labels: string[] | null = null;
  let labelType: ExperimentResult["labelType"] = null;
  let task: ResolvedTask;
  {
    const want = config.task ?? "auto";
    if (!targetCol) task = defaultTask(spec, "numeric", 0);
    else {
      const keys = new Set<string>();
      targetCol.valid.forEach((ok, i) => ok && keys.add(cellKey(targetCol, i)));
      const autoTask = defaultTask(spec, targetKind, keys.size);
      task = want === "auto" ? autoTask : want === "regression" ? "regression" : keys.size <= 2 ? "binary" : "multiclass";
      if (spec.family === "classification" && task === "regression") throw new Error(`${spec.label} is a classifier: the task cannot be regression.`);
      if (spec.family === "regression" && spec.id !== "mlp" && isClassificationTask(task)) throw new Error(`${spec.label} is a regressor: choose a classifier for a categorical target.`);
      if (task === "regression" && targetKind === "categorical") throw new Error(`Target "${targetCol.meta.name}" is not numeric: regression needs a numeric target.`);
      if (isClassificationTask(task)) {
        const numeric = targetKind === "numeric" || targetCol.meta.storedType === "Boolean";
        labelType = targetKind === "numeric" ? "number" : targetCol.meta.storedType === "Boolean" ? "boolean" : "string";
        labels = [...keys].sort((a, b) => (numeric && labelType === "number" ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0));
        if (labels.length < 2) throw new Error(`Target "${targetCol.meta.name}" has a single class.`);
        if (labels.length > 50) warnings.push(`The target has ${labels.length} classes: check that it is really categorical.`);
      }
    }
  }
  const labelIndex = labels ? new Map(labels.map((l, i) => [l, i])) : null;
  const k = labels?.length ?? 0;

  const stratifyCol = columnOfRole(ds, input.roles, "stratify") ?? (isClassificationTask(task) ? targetCol : null);
  const used = usedRows(targetCol, pipeline);
  if (used) warnings.push(`${ds.rowIds.length - used.length} row(s) without a target were left out: nothing is learned from them, and they are not evaluated.`);
  const planned = planOn(ex, ds, input.roles, protocol, seed, stratifyCol?.meta.id ?? null, used);
  const refit = protocol.refit ?? true;
  const cv = planned.length > 1 || ["kfold", "repeated_kfold", "stratified_kfold", "group_kfold", "time_series_cv"].includes(protocol.kind);
  const totalFits = planned.length + (cv && refit ? 1 : 0);

  let featureNames: string[] = [];
  const dummy = isClassificationTask(task) ? getAlgorithm("dummy_classifier") : task === "regression" ? getAlgorithm("dummy_regressor") : null;
  const doBaselines = (config.baselines ?? true) && !!dummy;

  /** Runs the pipeline with these partitions and returns model inputs for each part. */
  async function prepare(fitRows: number[], evals: Array<{ name: string; rows: number[] }>) {
    const ids = (rows: number[]) => rows.map((i) => ds.rowIds[i]!);
    const partitions: Partitions = {
      kind: "evaluation",
      names: ["train", ...evals.map((e) => e.name)],
      rowIds: Object.fromEntries([["train", ids(fitRows)], ...evals.map((e) => [e.name, ids(e.rows)])]),
      fitPartition: "train",
      seed: seed.toString(),
      stratified: false,
    };
    if (evals.length) checks.push(...contaminationCheck(ds, input.roles, partitions));
    let out = ds;
    let roles = input.roles;
    let fitted: FittedPipeline | null = null;
    let parts = partitions;
    if (!pipeline) checks.push(...leakageWarnings(ex, ds, input.roles, {}, partitions));
    if (pipeline) {
      const run = await runPipeline(ex, ds, input.roles, pipeline, {
        partitions,
        seed,
        ...(protocol.timeColumn ? { timeColumn: protocol.timeColumn } : {}),
        keepStepOutputs: false,
        ...(input.datasets ? { datasets: input.datasets } : {}),
        ...(ctx.isCancelled ? { isCancelled: ctx.isCancelled } : {}),
        ...(ctx.onProgress ? { onProgress: (p: { stepIndex: number; total: number; label: string }) => ctx.onProgress!({ stage: "pipeline", done: p.stepIndex, total: p.total, label: p.label }) } : {}),
      });
      out = run.output;
      roles = run.roles;
      fitted = run.fitted;
      parts = run.partitions ?? partitions;
      for (const f of run.record.checks) if (f.severity === "error" || f.severity === "warning") checks.push(f);
      if (input.validationName) {
        const signs = signsOfValidation(run.fitted, ds, run.output, partitions.rowIds.train!);
        const give = "Give the validation data as they were before any preparation, like the training data.";
        if (signs.says === "prepared") throw new PipelineRunError(`“${input.validationName}” looks already prepared: ${signs.because}. The script prepares the validation data itself: the scores would be wrong. ${give}`, 0, pipeline.steps[0]!.id);
        if (signs.because) warnings.push(`In “${input.validationName}”, ${signs.because}: it may be prepared already, and the script prepared it again. ${give}`);
      }
    }
    const index = new Map(out.rowIds.map((id, i) => [id, i]));
    const rowsOf = (name: string) => (parts.rowIds[name] ?? []).map((id) => index.get(id)).filter((i): i is number => i !== undefined);
    const tCol = targetCol ? out.columns.find((c) => roles[c.meta.id] === "target") ?? null : null;
    if (targetCol && !tCol) throw new Error(`The script removes the target column "${targetCol.meta.name}".`);
    if (tCol && out !== ds) targetChanged(tCol, out.rowIds);
    const wCol = out.columns.find((c) => roles[c.meta.id] === "weight") ?? null;
    if (wCol) {
      const bad = rowsOf("train").find((i) => !(tCol && !tCol.valid[i]) && (!wCol.valid[i] || !Number.isFinite(Number(wCol.values[i])) || Number(wCol.values[i]) < 0));
      const row = bad === undefined ? -1 : ds.rowIds.indexOf(out.rowIds[bad]!);
      if (bad !== undefined && row < 0) throw new Error(`The script makes new rows (smote), and they have no weight: the column "${wCol.meta.name}" cannot weigh them. Leave out the step, or give that column the role "exclude".`);
      if (bad !== undefined) throw new Error(`The column "${wCol.meta.name}" holds the weight of each row, and row ${row} has ${wCol.valid[bad] ? String(wCol.values[bad]) : "none"}: a weight is a number, 0 or more.`);
    }
    const feats = out.columns.filter((c) => (roles[c.meta.id] ?? "feature") === "feature");
    if (!feats.length) throw new Error("No feature column (role feature) is left after the script.");
    const build = (rows: number[]) => {
      const keep = tCol ? rows.filter((i) => tCol.valid[i]) : rows;
      const { X, nFeatures, featureNames: names } = buildX(out, feats.map((c) => c.meta.id), keep);
      featureNames = names;
      const y = tCol ? keep.map((i) => (isClassificationTask(task) ? labelIndex!.get(cellKey(tCol, i))! : Number(tCol.values[i]))) : undefined;
      const w = wCol ? keep.map((i) => Number(wCol.values[i])) : undefined;
      return { X, nFeatures, y, w, rowIds: keep.map((i) => out.rowIds[i]!), dropped: rows.length - keep.length };
    };
    const train = build(rowsOf("train"));
    if (train.dropped) warnings.push(`${train.dropped} training row(s) with a missing target were left out.`);
    return { train, evals: evals.map((e) => ({ name: e.name, ...build(rowsOf(e.name)) })), fitted, hasWeights: !!wCol };
  }

  /** A script that changes the target: other classes can't be learned, and numbers in another unit give predictions in that unit. */
  function targetChanged(t: ColumnData, rowIds: readonly string[]): void {
    const name = targetCol!.meta.name;
    if (labelIndex) {
      const other = t.values.findIndex((_, i) => t.valid[i] && !labelIndex.has(cellKey(t, i)));
      if (other >= 0) throw new Error(`The script changes the classes of the target "${name}" (${cellKey(t, other)} is none of ${labels!.slice(0, 5).join(", ")}). A model learns the classes as they are written, texts included: leave the target out of this step, or change it before the training with Data.run.`);
      return;
    }
    const at = new Map(ds.rowIds.map((id, i) => [id, i]));
    const moved = rowIds.some((id, i) => at.has(id) && t.valid[i] && targetCol!.valid[at.get(id)!] && Number(t.values[i]) !== Number(targetCol!.values[at.get(id)!]));
    const text = `The script changes the values of the target "${name}": the predictions and the metrics are in its new unit, not in the one of the file.`;
    if (moved && !warnings.includes(text)) warnings.push(text);
  }

  /** Fit `s` on the training part (classes re-indexed to those present). */
  function fitOn(s: AlgorithmSpec, sp: ParamValues, part: { X: number[]; nFeatures: number; y: number[] | undefined; w: number[] | undefined }) {
    let tr = part;
    if (part.w?.includes(0) && s.supports.sampleWeight) {
      // A row of weight 0 is not there: a tree would count it, and could cut beside it.
      const keep = part.w.flatMap((v, i) => (v > 0 ? [i] : []));
      if (!keep.length) throw new Error("Every training row has the weight 0.");
      const p = part.nFeatures;
      tr = { nFeatures: p, X: keep.flatMap((i) => part.X.slice(i * p, (i + 1) * p)), y: part.y && keep.map((i) => part.y![i]!), w: keep.map((i) => part.w![i]!) };
    }
    const nRows = tr.X.length / tr.nFeatures;
    if (nRows < 1) throw new Error("The training part is empty.");
    let local: number[] | null = null;
    let y = tr.y;
    if (isClassificationTask(task)) {
      local = [...new Set(y!)].sort((a, b) => a - b);
      if (local.length < 2) throw new Error("A training part contains a single class: use stratified folds or fewer folds.");
      const m = new Map(local.map((g, i) => [g, i]));
      y = y!.map((g) => m.get(g)!);
    }
    const nc = local?.length;
    const localTask: ResolvedTask = isClassificationTask(task) ? (nc! <= 2 ? "binary" : "multiclass") : task;
    const progress: FitProgress | null = ctx.onProgress || ctx.isCancelled || ctx.resume ? { onProgress: (done, total, detail) => ctx.onProgress?.({ stage: "model", done, total, label: s.label, ...(detail?.loss ? { loss: detail.loss } : {}) }), isCancelled: () => !!ctx.isCancelled?.(), ...(ctx.resume ? { resume: ctx.resume } : {}) } : null;
    const out = s.fit(ex, { X: tr.X, nFeatures: tr.nFeatures, nRows, task: localTask, featureNames, ...(y ? { y } : {}), ...(nc !== undefined ? { nClasses: nc } : {}), ...(tr.w && s.supports.sampleWeight ? { sampleWeights: tr.w } : {}), ...(progress ? { progress } : {}) }, sp);
    return { out, local };
  }

  /** Predictions in global class ids, probabilities widened to all k classes. */
  function predictWith(s: AlgorithmSpec, state: unknown, local: number[] | null, X: number[]): PredictOutput {
    const o = s.predict(ex, state as never, X);
    if (!local) return o;
    const res: PredictOutput = { predictions: o.predictions.map((i) => local[Math.trunc(i)] ?? -1) };
    if (o.proba && o.width) {
      const n = o.predictions.length;
      const proba = new Array<number>(n * k).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j < o.width; j++) proba[i * k + local[j]!] = o.proba[i * o.width + j]!;
      res.proba = proba;
      res.width = k;
    }
    if (o.decision && local.length === 2 && k === 2) res.decision = o.decision;
    return res;
  }

  const truthCol = input.truthId ? input.dataset.columns.find((c) => c.meta.id === input.truthId) : undefined;
  const truthOf = truthCol ? new Map(input.dataset.rowIds.map((id, i) => [id, truthCol.valid[i] ? String(truthCol.values[i]) : null])) : null;
  const metricsOf = (part: { X: number[]; nFeatures: number; rowIds: string[]; y?: number[] | undefined }, o: PredictOutput): MetricValues => {
    if (task === "clustering" || task === "anomaly") {
      return { ...withoutTargetMetrics(ex, task, part.X, part.nFeatures, o.predictions), ...(truthOf ? knownAnswerMetrics(ex, task, part.rowIds.map((id) => truthOf.get(id) ?? null), o) : {}) };
    }
    if (!part.y) return {};
    return task === "regression" ? regressionMetrics(ex, part.y, o.predictions) : isClassificationTask(task) ? classificationMetrics(ex, part.y, o.predictions, k, o.proba, o.decision) : {};
  };

  const splits: SplitOutcome[] = [];
  const pi = config.permutationImportance ?? null;
  if (pi && !(task === "regression" || isClassificationTask(task))) throw new Error("Permutation importance needs a supervised task.");
  const piSplits: NonNullable<ExperimentResult["permutationImportance"]>["perSplit"] = [];
  let piSet = "";
  let finalModel: { state: Record<string, unknown>; local: number[] | null; fitted: FittedPipeline | null; converged: boolean | null; n: number; trainOutput: PredictOutput | null; X: number[]; nFeatures: number; y: number[] | null; rowIds: string[]; weighted: boolean } | null = null;
  const dummyParams = dummy ? resolveAlgorithmParams(dummy) : {};
  let done = 0;
  for (const sp of planned) {
    cancelled();
    ctx.onProgress?.({ stage: "fit", done, total: totalFits });
    const prep = await freeAfterStep(ex, () => prepare(sp.fit, sp.evals));
    // The rest of the fold runs in one go: its buffers (the model, the matrices) are freed at its end.
    const mark = ex.heapMark() >>> 0;
    try {
      const tFit = performance.now();
      const { out, local } = fitOn(spec, params, prep.train);
      const fitMs = performance.now() - tFit;
      const trainPred = predictWith(spec, out.state, local, prep.train.X);
      const base = doBaselines ? fitOn(dummy!, dummyParams, prep.train) : null;
      const evals: EvalSetOutcome[] = prep.evals.map((e) => {
        const o = predictWith(spec, out.state, local, e.X);
        const b = base ? predictWith(dummy!, base.out.state, base.local, e.X) : null;
        return {
          name: e.name,
          rowIds: e.rowIds,
          yTrue: e.y ?? [],
          predictions: o.predictions,
          ...(o.proba ? { proba: o.proba } : {}),
          ...(o.decision ? { decision: o.decision } : {}),
          ...(o.scores ? { scores: o.scores } : {}),
          metrics: metricsOf(e, o),
          baselineMetrics: b ? metricsOf(e, b) : {},
        };
      });
      if (protocol.kind === "none" && trainPred) {
        evals.push({ name: "train", rowIds: prep.train.rowIds, yTrue: prep.train.y ?? [], predictions: trainPred.predictions, ...(trainPred.scores ? { scores: trainPred.scores } : {}), ...(trainPred.proba ? { proba: trainPred.proba } : {}), metrics: metricsOf(prep.train, trainPred), baselineMetrics: {} });
      }
      if (pi) {
        const target = prep.evals[0] ?? (protocol.kind === "none" ? { name: "train", ...prep.train } : null);
        if (target && target.y && target.y.length) {
          cancelled();
          piSet = target.name;
          const r = permutationImportance(ex, (X) => predictWith(spec, out.state, local, X), { X: target.X, nFeatures: target.nFeatures, y: target.y, task: task as "regression" | "binary" | "multiclass", ...(k ? { nClasses: k } : {}) }, { nRepeats: pi.nRepeats ?? 5, scoring: pi.scoring ?? "auto", seed: BigInt(pi.seed ?? seed) + BigInt(sp.repeat * 1000 + sp.fold) });
          piSplits.push({ repeat: sp.repeat, fold: sp.fold, baseline: r.baseline, mean: r.mean, std: r.std });
        }
      }
      splits.push({
        repeat: sp.repeat,
        fold: sp.fold,
        nTrain: prep.train.X.length / prep.train.nFeatures,
        trainMetrics: trainPred ? metricsOf(prep.train, trainPred) : {},
        evals,
        converged: out.converged,
        nIter: out.nIter ?? null,
        warnings: out.warnings ?? [],
        fitMs,
      });
      if (prep.hasWeights && !spec.supports.sampleWeight && splits.length === 1) warnings.push(`${spec.label} does not use sample weights: the weight column is ignored.`);
      if (!cv || !refit) finalModel ??= { state: out.state as Record<string, unknown>, local, fitted: prep.fitted, converged: out.converged, n: prep.train.X.length / prep.train.nFeatures, trainOutput: trainPred, X: prep.train.X, nFeatures: prep.train.nFeatures, y: prep.train.y ?? null, rowIds: prep.train.rowIds, weighted: !!prep.hasWeights };
      done++;
    } finally {
      ex.heapReset(mark);
    }
  }

  if (cv && refit) {
    cancelled();
    ctx.onProgress?.({ stage: "refit", done, total: totalFits });
    const prep = await prepare(used ?? ds.rowIds.map((_, i) => i), []);
    const { out, local } = fitOn(spec, params, prep.train);
    finalModel = { state: out.state as Record<string, unknown>, local, fitted: prep.fitted, converged: out.converged, n: prep.train.X.length / prep.train.nFeatures, trainOutput: null, X: prep.train.X, nFeatures: prep.train.nFeatures, y: prep.train.y ?? null, rowIds: prep.train.rowIds, weighted: !!prep.hasWeights };
    done++;
  }
  ctx.onProgress?.({ stage: "done", done, total: totalFits });

  // Out-of-fold predictions (first repeat).
  let oof: ExperimentResult["oof"] = null;
  if (cv && protocol.kind !== "time_series_cv") {
    const rowIds: string[] = [];
    const yTrue: number[] = [];
    const predictions: number[] = [];
    const proba: number[] = [];
    const pos = new Map(ds.rowIds.map((id, i) => [id, i]));
    const items: Array<{ at: number; id: string; y: number; p: number; pr?: number[] }> = [];
    for (const s of splits.filter((x) => x.repeat === 0)) {
      const e = s.evals[0]!;
      e.rowIds.forEach((id, i) => items.push({ at: pos.get(id) ?? Number.MAX_SAFE_INTEGER, id, y: e.yTrue[i]!, p: e.predictions[i]!, ...(e.proba ? { pr: e.proba.slice(i * k, (i + 1) * k) } : {}) }));
    }
    items.sort((a, b) => a.at - b.at);
    for (const it of items) {
      rowIds.push(it.id);
      yTrue.push(it.y);
      predictions.push(it.p);
      if (it.pr) proba.push(...it.pr);
    }
    oof = { rowIds, yTrue, predictions, ...(proba.length === items.length * k && k ? { proba } : {}) };
  }

  // Summaries by evaluation set.
  const setNames = [...new Set(splits.flatMap((s) => s.evals.map((e) => e.name)))];
  const summary = Object.fromEntries(setNames.map((n) => [n, summarize(ex, splits.flatMap((s) => s.evals.filter((e) => e.name === n).map((e) => e.metrics)))]));
  const baselineSummary = Object.fromEntries(setNames.map((n) => [n, summarize(ex, splits.flatMap((s) => s.evals.filter((e) => e.name === n).map((e) => e.baselineMetrics)))]));
  summary.train = summarize(ex, splits.map((s) => s.trainMetrics));

  // Convergence and scale warnings.
  const notConverged = splits.filter((s) => s.converged === false).length;
  if (notConverged) warnings.push(`${notConverged} of ${splits.length} fit(s) stopped before convergence.`);
  for (const w of new Set(splits.flatMap((s) => s.warnings))) warnings.push(w);
  if (spec.scaleSensitive && !pipelineHasFamily(input.pipeline, "scale") && finalModel) {
    const feats = ds.columns.filter((c) => (input.roles[c.meta.id] ?? "feature") === "feature" && ["Integer", "Float"].includes(c.meta.storedType));
    const sds = feats
      .map((c) => c.values.map(Number).filter((v, i) => c.valid[i] && Number.isFinite(v)))
      .filter((v) => v.length >= 2)
      .map((v) => apiSampleStd(ex, v))
      .filter((s) => s > 0);
    if (sds.length >= 2) {
      const sorted = [...sds].sort((a, b) => a - b);
      if (sorted[sorted.length - 1]! > 10 * sorted[0]!) {
        warnings.push(`${spec.label} is sensitive to feature scales and the features' spreads differ by more than 10× with no scaling step: add a scaler to the script.`);
      }
    }
  }

  // One finding per kind and message (the same check runs once per fold).
  const seen = new Set<string>();
  const uniqueChecks = checks.filter((c) => {
    const key = `${c.id}|${c.message}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  const fm = finalModel!;
  let introspection: Record<string, unknown> | null = null;
  try {
    introspection = spec.introspect ? spec.introspect(ex, fm.state as never, featureNames) : null;
  } catch (e) {
    warnings.push(`Model details unavailable: ${e instanceof Error ? e.message : String(e)}`);
  }
  const state = fm.local ? { ...fm.state, classIds: fm.local } : fm.state;
  // Training-data profile of the final model's inputs: extrapolation flags at prediction time.
  let trainingProfile: TrainingProfile | null = null;
  if (fm.n >= 2 && fm.nFeatures > 0) {
    try {
      trainingProfile = fitTrainingProfile(ex, fm.X, fm.nFeatures, featureNames);
    } catch (e) {
      warnings.push(`Training profile unavailable (no extrapolation flags): ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  let diagnostics: ModelDiagnostics | null = null;
  try {
    diagnostics = trainingDiagnostics(ex, spec.id, fm.X, fm.nFeatures, fm.rowIds, fm.trainOutput);
  } catch (e) {
    warnings.push(`Diagnostic charts unavailable: ${e instanceof Error ? e.message : String(e)}`);
  }
  return {
    algorithmId: spec.id,
    algorithmVersion: spec.version,
    params: serializeParams(params),
    task,
    protocol: { ...protocol, seed: seed.toString() },
    featureNames,
    targetName: targetCol?.meta.name ?? null,
    labels,
    labelType,
    splits,
    oof,
    summary,
    baselineSummary,
    final: { state, introspection, fittedPipeline: fm.fitted, converged: fm.converged, nTrainRows: fm.n, trainOutput: fm.trainOutput, trainRowIds: fm.rowIds, trainingProfile, diagnostics },
    datasetFingerprint: ds.fingerprint,
    warnings,
    checks: uniqueChecks,
    timings: { totalMs: performance.now() - t0 },
    ...(pi && piSplits.length
      ? {
          permutationImportance: {
            evalSet: piSet,
            scoring: pi.scoring ?? "auto",
            nRepeats: pi.nRepeats ?? 5,
            features: featureNames,
            perSplit: piSplits,
            mean: featureNames.map((_, j) => apiMean(ex, piSplits.map((x) => x.mean[j]!))),
            stdAcrossSplits: piSplits.length >= 2 ? featureNames.map((_, j) => apiSampleStd(ex, piSplits.map((x) => x.mean[j]!))) : null,
          },
        }
      : {}),
  };
}
