/**
 * Training (SDK Implementation §12, §18.7, Step 8 C): `model.train(target, data, options)` builds
 * the experiment exactly as Train a Model does — the roles (`experimentRolesCore`), the task in
 * force, the protocol and seed, a separate validation dataset joined as a predefined split
 * (`buildExperimentCore`), the pre-flight blockers — then runs the website's "experiment.run" job
 * on a worker thread. The training dataset's preprocessing chain goes into the model file as No-Code
 * keeps it (`preprocessingOf`); a `script` (data as imported only) is refitted inside every
 * training part (`ExperimentInput.pipeline`).
 */
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import { taskInForce, trainBlockersCore, trainProblemsCore, memoryNoteCore, type Blocker } from "../../../../src/app-core/preflight";
import { buildExperimentCore, experimentRolesCore, nonNumericColumns, preprocessingOf, type TrainingPreprocessing } from "../../../../src/app-core/training";
import type { ColumnSelector } from "../../../../src/pipeline/selector";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import type { EvaluationProtocol, ExperimentConfig, ExperimentInput, ExperimentResult, ProtocolKind } from "../../../../src/evaluation/protocol";
import { getAlgorithm, type AlgorithmSpec } from "../../../../src/models/registry";
import { readArtifact, type TrainingConfigFile } from "../../../../src/registry/formats";
import { FACTORY_CELL_WARN_PRODUCT, FACTORY_MEMORY_WARN_BYTES } from "../../../../src/settings/defaults";
import { t } from "../../../../src/i18n/translate";
import type { Pipeline } from "../../../../src/pipeline/spec";
import { Dataset, requireImported, stateOf, type DatasetState } from "../data/dataset";
import { DataScript, pipelineForTraining } from "../data/script";
import { ColumnNotFoundError, OptionError, UnsupportedFormatError } from "../internal/errors";
import { closest } from "../internal/options";
import { readBytes } from "../runtime/fs";
import { loadEngine } from "../runtime/engine";

/** Train a Model's evaluation choices (§12), SDK names. */
export interface ProtocolOptions {
  kind?: Exclude<ProtocolKind, "predefined">;
  test?: number;
  validation?: number;
  n_folds?: number;
  n_repeats?: number;
  stratify?: boolean;
  shuffle?: boolean;
  /** A column name (default: the column with the role "group"). */
  group_column?: string;
  /** A column name (default: the column with the role "time"). */
  time_column?: string;
  p?: number;
  refit?: boolean;
}

export interface TrainOptions {
  /** "auto" (default): from the target's type; an Integer target needs a choice, as in No-Code. */
  task?: "auto" | "regression" | "classification";
  /** Default: every column except the target and the columns whose role is not "feature". */
  features?: { include: ReadonlyArray<string | number> } | { exclude: ReadonlyArray<string | number> };
  /** A separate validation dataset (path or Dataset): No-Code's "Use a validation dataset". */
  validation_data?: string | Dataset;
  /** Default: No-Code's, holdout 20 % (stratified, shuffled). */
  protocol?: ProtocolOptions;
  /** Digits (default "0"). */
  seed?: string | number | bigint;
  /** Score the baseline models on the same splits (engine default: true). */
  baselines?: boolean;
  /** Permutation importance (engine only, not in No-Code's page). */
  permutation_importance?: { n_repeats?: number; scoring?: string; seed?: string | number | bigint } | null;
  /** A preprocessing script (DataScript, path or object) refitted inside every training part: data as imported only. */
  script?: DataScript | string | Record<string, unknown>;
  /** A training configuration (spinoml-training-config, path or object), applied first: explicit options win. */
  config?: string | Record<string, unknown>;
  /** Progress callback (also `run.on("progress", …)`). */
  on_progress?: (p: TrainingProgress) => void;
}

export interface TrainingProgress {
  stage: string;
  done: number;
  total: number;
  label?: string;
}

export const UI_PROTOCOL: EvaluationProtocol = { kind: "holdout", test: 0.2, stratify: true, shuffle: true, nFolds: 5, nRepeats: 3 };
const THRESHOLDS = { memoryWarnBytes: FACTORY_MEMORY_WARN_BYTES, cellWarnProduct: FACTORY_CELL_WARN_PRODUCT };
const KINDS: readonly string[] = ["holdout", "train_val_test", "kfold", "repeated_kfold", "stratified_kfold", "group_kfold", "leave_one_out", "leave_p_groups_out", "temporal", "time_series_cv", "none"];
const TRAIN_KEYS = ["task", "features", "validation_data", "protocol", "seed", "baselines", "permutation_importance", "script", "config", "on_progress"] as const;

function checkKeys(o: unknown, known: readonly string[], where: string, what: string): Record<string, unknown> {
  if (o === undefined || o === null) return {};
  if (typeof o !== "object" || Array.isArray(o)) throw new OptionError(`${where}: ${what} must be an object.`, {});
  const bad = Object.keys(o).filter((k) => !known.includes(k));
  if (bad.length) {
    const hints = bad.map((k) => {
      const c = closest(k, known);
      return `"${k}"${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}`;
    });
    throw new OptionError(`${where}: unknown ${what} ${hints.join(", ")}. Known: ${known.join(", ")}.`, { unknown: bad, known: [...known] });
  }
  return o as Record<string, unknown>;
}

/** Digits, as Train a Model's seed field (`seedOfSettings`); anything else is refused (not replaced by "0"). */
export function seedText(v: unknown, where: string, option = "seed"): string {
  const s = typeof v === "bigint" ? v.toString() : typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? String(v) : typeof v === "string" ? v.trim() : null;
  if (s === null || !/^\d+$/.test(s)) throw new OptionError(`${where}: "${option}" is a whole number ≥ 0 (digits), got ${JSON.stringify(typeof v === "bigint" ? String(v) : v)}.`, { option });
  return s;
}

const num = (v: unknown, where: string, k: string, ok: (x: number) => boolean, rule: string) => {
  if (typeof v !== "number" || !ok(v)) throw new OptionError(`${where}: "protocol.${k}" ${rule} (got ${JSON.stringify(v)}).`, { option: `protocol.${k}` });
  return v;
};

/** SDK protocol options → the engine's protocol (No-Code's default under what is given). */
export function protocolOf(o: unknown, ds: CanonicalDataset, base: EvaluationProtocol, where: string): EvaluationProtocol {
  const p = checkKeys(o, ["kind", "test", "validation", "n_folds", "n_repeats", "stratify", "shuffle", "group_column", "time_column", "p", "refit"], where, "protocol option");
  const out: EvaluationProtocol = { ...base };
  if (p.kind !== undefined) {
    if (typeof p.kind !== "string" || !KINDS.includes(p.kind)) throw new OptionError(`${where}: "protocol.kind" is one of ${KINDS.map((k) => `"${k}"`).join(", ")}${typeof p.kind === "string" && closest(p.kind, KINDS).length ? ` (did you mean "${closest(p.kind, KINDS)[0]}"?)` : ""}.`, { option: "protocol.kind" });
    out.kind = p.kind as ProtocolKind;
  }
  const share = (x: number) => x > 0 && x < 1;
  if (p.test !== undefined) out.test = num(p.test, where, "test", share, "is a share between 0 and 1");
  if (p.validation !== undefined) out.validation = num(p.validation, where, "validation", share, "is a share between 0 and 1");
  if (p.n_folds !== undefined) out.nFolds = num(p.n_folds, where, "n_folds", (x) => Number.isInteger(x) && x >= 2, "is a whole number ≥ 2");
  if (p.n_repeats !== undefined) out.nRepeats = num(p.n_repeats, where, "n_repeats", (x) => Number.isInteger(x) && x >= 1, "is a whole number ≥ 1");
  if (p.p !== undefined) out.p = num(p.p, where, "p", (x) => Number.isInteger(x) && x >= 1, "is a whole number ≥ 1");
  for (const k of ["stratify", "shuffle", "refit"] as const) {
    if (p[k] === undefined) continue;
    if (typeof p[k] !== "boolean") throw new OptionError(`${where}: "protocol.${k}" is true or false.`, { option: `protocol.${k}` });
    out[k] = p[k] as boolean;
  }
  const names = ds.columns.map((c) => c.meta.name);
  for (const [k, e] of [["group_column", "groupColumn"], ["time_column", "timeColumn"]] as const) {
    if (p[k] === undefined || p[k] === null) continue;
    const col = ds.columns.find((c) => c.meta.name === p[k]);
    if (!col) {
      const s = typeof p[k] === "string" ? closest(p[k] as string, names) : [];
      throw new ColumnNotFoundError(`${where}: "protocol.${k}": no column ${JSON.stringify(p[k])}${s.length ? ` (did you mean ${s.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { column: String(p[k]), suggestions: s });
    }
    out[e] = col.meta.id;
  }
  return out;
}

/** The engine protocol → SDK names (column ids → names). */
export function protocolView(p: Record<string, unknown>, ds: CanonicalDataset | null): Record<string, unknown> {
  const nameOf = (id: unknown) => ds?.columns.find((c) => c.meta.id === id)?.meta.name ?? id;
  const keys: Record<string, string> = { nFolds: "n_folds", nRepeats: "n_repeats", groupColumn: "group_column", timeColumn: "time_column" };
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(p)) {
    if (k === "splits") continue;
    out[keys[k] ?? k] = k === "groupColumn" || k === "timeColumn" ? nameOf(v) : typeof v === "bigint" ? v.toString() : v;
  }
  return out;
}

/** A training configuration file (path or object) as No-Code reads it (`readArtifact`). */
export async function readTrainingConfig(v: unknown, where: string): Promise<TrainingConfigFile> {
  let text: string;
  if (typeof v === "string") text = (await readSpinomlFile(v, ["spinoml-training-config"], where)).text;
  else if (v && typeof v === "object" && !Array.isArray(v)) text = JSON.stringify(v);
  else throw new OptionError(`${where}: "config" is the path of a training configuration file or its object.`, { option: "config" });
  try {
    return readArtifact(text, ["trainingConfig"]).items[0]!.value as TrainingConfigFile;
  } catch (err) {
    throw new UnsupportedFormatError(`${where}: "config": ${(err as Error).message}`, { option: "config" });
  }
}

async function asDataset(v: unknown, where: string, option: string): Promise<Dataset> {
  if (v instanceof Dataset) return v;
  if (typeof v === "string") return Dataset.load(v);
  throw new OptionError(`${where}: "${option}" is a Dataset or the path of a CSV file.`, { option });
}

function columnOf(ds: CanonicalDataset, ref: unknown, where: string, what: string): string {
  const names = ds.columns.map((c) => c.meta.name);
  if (typeof ref === "number") {
    if (!Number.isInteger(ref) || ref < 0 || ref >= names.length) throw new ColumnNotFoundError(`${where}: ${what} index ${ref} is outside the dataset (${names.length} columns: 0 to ${names.length - 1}).`, { column: ref });
    return ds.columns[ref]!.meta.id;
  }
  if (typeof ref !== "string") throw new OptionError(`${where}: ${what} is a column name or a 0-based index.`, {});
  const col = ds.columns.find((c) => c.meta.name === ref);
  if (!col) {
    const s = closest(ref, names);
    throw new ColumnNotFoundError(`${where}: ${what}: no column "${ref}"${s.length ? ` (did you mean ${s.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { column: ref, suggestions: s });
  }
  return col.meta.id;
}

/** Everything a training needs, built as Train a Model builds it. */
export interface PreparedTraining {
  input: ExperimentInput;
  config: ExperimentConfig;
  evalLabel: Record<string, string>;
  /** The data the experiment runs on (the training dataset, or it joined with the validation dataset). */
  dataset: CanonicalDataset;
  train: DatasetState;
  validation: DatasetState | null;
  spec: AlgorithmSpec;
  targetId: string | null;
  featureIds: string[];
  /** "auto" or the chosen task (training configuration files record it). */
  taskChoice: "auto" | "regression" | "classification";
  protocol: EvaluationProtocol;
  seed: string;
  prep: TrainingPreprocessing;
  /** Messages for `run.warnings` (training configuration, preprocessing that cannot be kept). */
  warnings: string[];
  blockers: Blocker[];
  onProgress: ((p: TrainingProgress) => void) | null;
}

/**
 * Train a Model's choices from the SDK arguments. `target`: a name or 0-based index; `null`: no
 * target; `undefined`: the training configuration's target, else the dataset's target role.
 */
export async function prepareTraining(spec: AlgorithmSpec, params: Record<string, unknown>, target: unknown, data: unknown, options: unknown, where: string): Promise<PreparedTraining> {
  const o = checkKeys(options, TRAIN_KEYS, where, "option");
  const warnings: string[] = [];
  const d = await asDataset(data, where, "data");
  const train = requireImported(d, "training");
  const ds = train.ds;
  // A training configuration first (Train › Upload training configuration); explicit options win.
  let cfg: TrainingConfigFile | null = null;
  if (o.config !== undefined) {
    cfg = await readTrainingConfig(o.config, where);
    const problems: string[] = [];
    const idOf = (n: string) => ds.columns.find((c) => c.meta.name === n)?.meta.id ?? null;
    if (target === undefined && cfg.target && !idOf(cfg.target)) problems.push(`target "${cfg.target}"`);
    if (o.features === undefined) {
      const missing = cfg.features.filter((n) => !idOf(n));
      if (missing.length) problems.push(`feature(s) ${missing.join(", ")}`);
    }
    if (o.validation_data === undefined && cfg.validation.mode === "dataset") problems.push(`validation dataset "${cfg.validation.datasetName ?? "?"}" (give validation_data)`);
    warnings.push(problems.length ? `Training configuration loaded; not found: ${problems.join("; ")}.` : "Training configuration loaded.");
  }
  // Target.
  let targetId: string | null;
  if (target === undefined) {
    const fromCfg = cfg?.target ? (ds.columns.find((c) => c.meta.name === cfg!.target)?.meta.id ?? null) : cfg ? null : undefined;
    targetId = fromCfg !== undefined ? fromCfg : (ds.columns.find((c) => train.roles[c.meta.id] === "target")?.meta.id ?? null);
  } else if (target === null) targetId = null;
  else targetId = columnOf(ds, target, where, "the target");
  // Task.
  const taskOpt = o.task ?? cfg?.task ?? "auto";
  if (taskOpt !== "auto" && taskOpt !== "regression" && taskOpt !== "classification") throw new OptionError(`${where}: "task" is "auto", "regression" or "classification".`, { option: "task" });
  const targetCol = targetId ? ds.columns.find((c) => c.meta.id === targetId)! : null;
  const task = taskInForce(targetCol, taskOpt === "auto" ? null : taskOpt);
  // Features (a ColumnSelector, as the Train page's).
  let selector: ColumnSelector = { mode: "exclude", explicit: [], rules: [] };
  if (o.features !== undefined && o.features !== null) {
    const f = checkKeys(o.features, ["include", "exclude"], where, '"features" key');
    if (f.include !== undefined && f.exclude !== undefined) throw new OptionError(`${where}: "features" takes "include" or "exclude", not both.`, { option: "features" });
    const list = f.include ?? f.exclude;
    if (!Array.isArray(list)) throw new OptionError(`${where}: "features" is { include: [columns] } or { exclude: [columns] }.`, { option: "features" });
    const ids = list.map((c) => columnOf(ds, c, where, "a feature"));
    if (f.include !== undefined && targetId && ids.includes(targetId)) throw new OptionError(`${where}: the target “${targetCol!.meta.name}” cannot be a feature.`, { option: "features" });
    selector = { mode: f.include !== undefined ? "include" : "exclude", explicit: ids, rules: [] };
  } else if (cfg && cfg.features.length) {
    const ids = cfg.features.flatMap((n) => ds.columns.filter((c) => c.meta.name === n).map((c) => c.meta.id));
    selector = { mode: "include", explicit: ids, rules: [] };
  }
  const roles = experimentRolesCore(ds, train.roles, targetId, selector);
  const featureIds = Object.entries(roles).filter(([, r]) => r === "feature").map(([k]) => k);
  // Validation and protocol.
  let validation: DatasetState | null = null;
  if (o.validation_data !== undefined && o.validation_data !== null) {
    if (o.protocol !== undefined) throw new OptionError(`${where}: give "validation_data" or "protocol", not both (a validation dataset is the evaluation, as in No-Code).`, { option: "protocol" });
    validation = requireImported(await asDataset(o.validation_data, where, "validation_data"), "validation");
  }
  const base: EvaluationProtocol = cfg ? ({ ...UI_PROTOCOL, ...(cfg.protocol as Partial<EvaluationProtocol>) } as EvaluationProtocol) : { ...UI_PROTOCOL };
  const protocol = protocolOf(o.protocol, ds, base, where);
  const seed = o.seed !== undefined ? seedText(o.seed, where) : cfg ? (/^\d+$/.test(String(cfg.seed ?? "0").trim()) ? String(cfg.seed ?? "0").trim() : "0") : "0";
  // Script (data as imported only) and the dataset's own preprocessing.
  let pipeline: Pipeline | null = null;
  if (o.script !== undefined && o.script !== null) {
    if (train.prep) throw new OptionError(`${where}: "script" is for data as imported: “${train.name}” was already preprocessed (version ${train.history[train.history.length - 1]!.version}), so its preprocessing goes into the model file and would be applied twice.`, { option: "script" });
    const sc = o.script instanceof DataScript ? o.script : typeof o.script === "string" ? await DataScript.load(o.script) : DataScript.fromObject(o.script, `${where} (script)`);
    pipeline = pipelineForTraining(sc, d, `${where} (script)`);
  }
  const prep = preprocessingOf({ versions: [{ version: 1, prep: train.prep }] } as never, 1);
  if (prep.unknown) warnings.push(t("tp.prepUnknown", { reason: prep.unknown }));
  // Pre-flight (Train's blockers). With a script, its steps turn the columns into numbers.
  const blockers = trainBlockersCore({
    datasetName: train.name,
    needsFixing: false,
    algorithm: spec,
    targetId,
    task,
    featureIds,
    nonNumeric: pipeline ? [] : nonNumericColumns(ds, featureIds),
    validationMissing: false,
  });
  const built = await buildExperimentCore({ dataset: ds, roles, algorithmId: spec.id, params, task, protocol, seed, validation: validation?.ds ?? null });
  const config: ExperimentConfig = { ...built.config };
  if (o.baselines !== undefined) {
    if (typeof o.baselines !== "boolean") throw new OptionError(`${where}: "baselines" is true or false.`, { option: "baselines" });
    config.baselines = o.baselines;
  }
  if (o.permutation_importance !== undefined && o.permutation_importance !== null) {
    const pi = checkKeys(o.permutation_importance, ["n_repeats", "scoring", "seed"], where, '"permutation_importance" key');
    if (pi.n_repeats !== undefined && !(typeof pi.n_repeats === "number" && Number.isInteger(pi.n_repeats) && pi.n_repeats >= 1)) throw new OptionError(`${where}: "permutation_importance.n_repeats" is a whole number ≥ 1.`, {});
    if (pi.scoring !== undefined && typeof pi.scoring !== "string") throw new OptionError(`${where}: "permutation_importance.scoring" is a metric id.`, {});
    config.permutationImportance = { ...(pi.n_repeats !== undefined ? { nRepeats: pi.n_repeats as number } : {}), ...(pi.scoring !== undefined ? { scoring: pi.scoring as never } : {}), ...(pi.seed !== undefined ? { seed: seedText(pi.seed, where, "permutation_importance.seed") } : {}) };
  }
  const input: ExperimentInput = { ...built.input, ...(pipeline ? { pipeline } : {}) };
  if (o.on_progress !== undefined && typeof o.on_progress !== "function") throw new OptionError(`${where}: "on_progress" is a function.`, { option: "on_progress" });
  return { input, config, evalLabel: built.evalLabel, dataset: built.dataset, train, validation, spec, targetId, featureIds, taskChoice: taskOpt, protocol, seed, prep, warnings, blockers, onProgress: (o.on_progress as PreparedTraining["onProgress"]) ?? null };
}

/** `Model.preflight`: what No-Code's pre-flight shows for this training (nothing runs). */
export interface PreflightReport {
  ok: boolean;
  /** What stops the training (No-Code's red lines). */
  blockers: Blocker[];
  /** The dataset problems shown under Train's dataset select (target, missing values, scales, imbalance, size). */
  dataset_problems: Array<{ id: string; text: string }>;
  /** The memory estimate and its warning (null below the size warnings). */
  memory: { size: string; warning: string | null };
  task: "regression" | "classification" | "unsupervised" | null;
}

export async function preflightOf(p: PreparedTraining): Promise<PreflightReport> {
  const ex = await loadEngine();
  const ds = p.train.ds;
  const problems = trainProblemsCore(ds, ex, { features: p.featureIds, target: p.targetId, scaleSensitive: p.spec.scaleSensitive ?? false }, THRESHOLDS);
  const mem = memoryNoteCore(ds, THRESHOLDS);
  const targetCol = p.targetId ? ds.columns.find((c) => c.meta.id === p.targetId)! : null;
  return {
    ok: p.blockers.length === 0,
    blockers: p.blockers.map((b) => ({ ...b })),
    dataset_problems: problems.map((x) => ({ id: x.id, text: x.text })),
    memory: { size: mem.size, warning: mem.warn },
    task: taskInForce(targetCol, p.taskChoice === "auto" ? null : p.taskChoice),
  };
}

/** Row id → 0-based row index in its dataset (the training or the validation dataset). */
export function rowIndexer(p: PreparedTraining): (id: string) => number {
  const m = new Map<string, number>();
  if (p.validation) {
    p.train.ds.rowIds.forEach((r, i) => m.set(`train:${r}`, i));
    p.validation.ds.rowIds.forEach((r, i) => m.set(`validation:${r}`, i));
  } else p.dataset.rowIds.forEach((r, i) => m.set(r, i));
  return (id) => m.get(id) ?? -1;
}

export type { ExperimentResult };
export { getAlgorithm };
