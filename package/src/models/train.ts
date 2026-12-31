/**
 * Training: `model.train(target, data, options)` builds
 * the experiment — the roles (`experimentRolesCore`), the task in
 * force, the protocol and seed, a separate validation dataset joined as a predefined split
 * (`buildExperimentCore`), the pre-flight blockers — then runs the "experiment.run" job
 * on a worker thread. The training dataset's preprocessing chain goes into the model file as the engine
 * keeps it (`preprocessingOf`); a `script` comes after it, and is refitted inside every
 * training part (`ExperimentInput.pipeline`).
 */
import { freeAfter, withArenaScope } from "../../../src/engine/memory";
import { readSpinomlFile } from "../internal/files";
import { taskInForce, trainBlockersCore, trainProblemsCore, memoryNoteCore, type Blocker } from "../../../src/workflow/preflight";
import { buildExperimentCore, experimentRolesCore, nonNumericColumns, preprocessingOf, type TrainingPreprocessing } from "../../../src/workflow/training";
import type { ColumnSelector } from "../../../src/pipeline/selector";
import { cellValue } from "../data/values";
import type { CanonicalDataset } from "../../../src/dataset/types";
import type { EvaluationProtocol, ExperimentConfig, ExperimentInput, ExperimentResult, ProtocolKind } from "../../../src/evaluation/protocol";
import { getAlgorithm, type AlgorithmSpec } from "../../../src/models/registry";
import { readArtifact, type TrainingConfigFile } from "../../../src/registry/formats";
import { t } from "../../../src/i18n/translate";
import type { Pipeline } from "../../../src/pipeline/spec";
import { alike, trainedColumn } from "../../../src/pipeline/conform";
import { applyFitted, namedIn } from "../../../src/pipeline/fitted";
import { decideData, farColumns, rangesOf, shownBy } from "../../../src/pipeline/evidence";
import { changedBy } from "../../../src/pipeline/lineage";
import type { Role } from "../../../src/dataset/roles";
import { asImported, Dataset, importedFrom, loadLike, readingOf, readOtherwise, requireImported, stateOf, type DatasetState } from "../data/dataset";
import { DataScript, pipelineForTraining } from "../data/script";
import { ColumnNotFoundError, OptionError, PreprocessingStateError, SchemaMismatchError, UnsupportedFormatError } from "../internal/errors";
import { uselessOptions } from "../../../src/models/no-effect";
import { resolveParams, type ParamValues } from "../../../src/core/params";
import { closest, unknownNames } from "../internal/options";
import { loadEngine } from "../runtime/engine";

/** The ways to measure a model. */
export type TrainingProtocolKind = Exclude<ProtocolKind, "predefined">;

/** How the model is evaluated. */
export interface ProtocolOptions {
  kind?: TrainingProtocolKind;
  test?: number;
  validation?: number;
  nFolds?: number;
  nRepeats?: number;
  stratify?: boolean;
  shuffle?: boolean;
  /** A column name (default: the column with the role "group"). */
  groupColumn?: string;
  /** A column name (default: the column with the role "time"). */
  timeColumn?: string;
  refit?: boolean;
}

export interface TrainOptions {
  /** "auto" (default): from the target's type. A column of whole numbers can be a quantity or a class: the model's own task decides, and the MLP needs a choice. */
  task?: "auto" | "regression" | "classification";
  /** Default: every column except the target and the columns whose role is not "feature". */
  features?: { include: ReadonlyArray<string | number> } | { exclude: ReadonlyArray<string | number> };
  /** A separate validation dataset (path or Dataset). */
  validationData?: string | Dataset;
  /** Default: holdout 20 % (stratified, shuffled); without a target (clustering, anomalies), every row is used. */
  protocol?: ProtocolOptions;
  /** Digits (default "0"). */
  seed?: string | number | bigint;
  /** Score the baseline models on the same splits (engine default: true). */
  baselines?: boolean;
  /** Permutation importance. */
  permutationImportance?: boolean | { nRepeats?: number; scoring?: string; seed?: string | number | bigint } | null;
  /** A preprocessing script (DataScript, path or object) refitted inside every training part. When the data went through other steps before, the model keeps both. */
  script?: DataScript | string | Record<string, unknown>;
  /** A training configuration (spinoml-training-config, path or object), applied first: explicit options win. */
  config?: string | Record<string, unknown>;
  /** Stops the training, which then rejects with CancelledError. */
  signal?: AbortSignal;
  /** Progress callback (also `run.on("progress", …)`). */
  onProgress?: (p: TrainingProgress) => void;
}

export interface TrainingProgress {
  stage: string;
  done: number;
  total: number;
  label?: string;
}

export const DEFAULT_PROTOCOL: EvaluationProtocol = { kind: "holdout", test: 0.2, stratify: true, shuffle: true, nFolds: 5 };
/** Options of `search`, named here so that a message about an unknown option can suggest them. */
export const SEARCH_OPTION_NAMES = ["spaces", "strategy", "iterations", "metric"] as const;
/** The scores of the permutation importance, by task. */
const SCORINGS = {
  regression: ["auto", "r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"],
  classification: ["auto", "accuracy", "balanced_accuracy", "neg_log_loss", "roc_auc"],
};
const KINDS: readonly string[] = ["holdout", "train_val_test", "kfold", "repeated_kfold", "stratified_kfold", "group_kfold", "temporal", "time_series_cv", "none"];
const TRAIN_KEYS = ["task", "features", "validationData", "protocol", "seed", "baselines", "permutationImportance", "script", "config", "onProgress"] as const;

function checkKeys(o: unknown, known: readonly string[], where: string, what: string, others: readonly string[] = []): Record<string, unknown> {
  if (o === undefined || o === null) return {};
  if (typeof o !== "object" || Array.isArray(o)) throw new OptionError(`${where}: ${what} must be an object.`, {});
  const bad = Object.keys(o).filter((k) => !known.includes(k));
  if (bad.length) {
    throw new OptionError(`${where}: unknown ${what} ${unknownNames(bad, [...others, ...known])}. Known: ${[...others, ...known].join(", ")}.${bad.includes("seed") ? " The seed goes beside it: train(target, data, { protocol, seed })." : ""}`, { unknown: bad, known: [...known] });
  }
  return o as Record<string, unknown>;
}

/** Digits; anything else is refused (not replaced by "0"). */
export function seedText(v: unknown, where: string, option = "seed"): string {
  const s = typeof v === "bigint" ? v.toString() : typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? String(v) : typeof v === "string" ? v.trim() : null;
  if (s === null || !/^\d+$/.test(s)) throw new OptionError(`${where}: "${option}" is a whole number ≥ 0 (digits), got ${JSON.stringify(typeof v === "bigint" ? String(v) : v)}.`, { option });
  return s;
}

const num = (v: unknown, where: string, k: string, ok: (x: number) => boolean, rule: string) => {
  if (typeof v !== "number" || !ok(v)) throw new OptionError(`${where}: "protocol.${k}" ${rule} (got ${JSON.stringify(v)}).`, { option: `protocol.${k}` });
  return v;
};

/** The protocol options → the engine's protocol (the default under what is given). */
/** The options each protocol reads. */
const PROTOCOL_KEYS: Record<string, readonly string[]> = {
  none: [],
  holdout: ["test", "stratify", "shuffle"],
  train_val_test: ["validation", "test", "stratify", "shuffle"],
  kfold: ["nFolds", "shuffle", "refit"],
  repeated_kfold: ["nFolds", "nRepeats", "refit"],
  stratified_kfold: ["nFolds", "nRepeats", "shuffle", "refit"],
  group_kfold: ["nFolds", "groupColumn", "shuffle", "refit"],
  temporal: ["test", "timeColumn"],
  time_series_cv: ["nFolds", "timeColumn", "refit"],
};

export function protocolOf(o: unknown, ds: CanonicalDataset, base: EvaluationProtocol, where: string): EvaluationProtocol {
  const p = checkKeys(o, ["kind", "test", "validation", "nFolds", "nRepeats", "stratify", "shuffle", "groupColumn", "timeColumn", "refit"], where, "protocol option");
  const out: EvaluationProtocol = { ...base };
  if (p.kind !== undefined) {
    if (typeof p.kind !== "string" || !KINDS.includes(p.kind)) throw new OptionError(`${where}: "protocol.kind" is one of ${KINDS.map((k) => `"${k}"`).join(", ")}${typeof p.kind === "string" && closest(p.kind, KINDS).length ? ` (did you mean "${closest(p.kind, KINDS)[0]}"?)` : ""}.`, { option: "protocol.kind" });
    out.kind = p.kind as ProtocolKind;
  }
  // An option without effect hides a mistake: groups that a "kfold" would mix, a validation part never made.
  const read = PROTOCOL_KEYS[out.kind] ?? [];
  const idle = Object.keys(p).filter((k) => k !== "kind" && p[k] !== undefined && p[k] !== null && !read.includes(k) && !(k === "stratify" && p[k] === false));
  if (p.kind !== undefined && idle.length) {
    const use = KINDS.filter((k) => idle.every((o) => PROTOCOL_KEYS[k]!.includes(o)));
    throw new OptionError(`${where}: ${idle.map((k) => `"protocol.${k}"`).join(", ")} ${idle.length > 1 ? "have" : "has"} no effect with "${out.kind}"${read.length ? `, which reads ${read.map((k) => `"${k}"`).join(", ")}` : ""}.${use.length ? ` ${idle.length > 1 ? "They go" : "It goes"} with ${use.map((k) => `"${k}"`).join(", ")}.` : ""}`, { option: `protocol.${idle[0]}` });
  }
  const share = (x: number) => x > 0 && x < 1;
  if (p.test !== undefined) out.test = num(p.test, where, "test", share, "is a share between 0 and 1");
  if (p.validation !== undefined) out.validation = num(p.validation, where, "validation", share, "is a share between 0 and 1");
  if (p.nFolds !== undefined) out.nFolds = num(p.nFolds, where, "nFolds", (x) => Number.isInteger(x) && x >= 2, "is a whole number ≥ 2");
  if (p.nRepeats !== undefined) out.nRepeats = num(p.nRepeats, where, "nRepeats", (x) => Number.isInteger(x) && x >= 1, "is a whole number ≥ 1");
  for (const k of ["stratify", "shuffle", "refit"] as const) {
    if (p[k] === undefined) continue;
    if (typeof p[k] !== "boolean") throw new OptionError(`${where}: "protocol.${k}" is true or false.`, { option: `protocol.${k}` });
    out[k] = p[k] as boolean;
  }
  const names = ds.columns.map((c) => c.meta.name);
  for (const k of ["groupColumn", "timeColumn"] as const) {
    if (p[k] === undefined || p[k] === null) continue;
    const col = ds.columns.find((c) => c.meta.name === p[k]);
    if (!col) {
      const s = typeof p[k] === "string" ? closest(p[k] as string, names) : [];
      throw new ColumnNotFoundError(`${where}: "protocol.${k}": no column ${JSON.stringify(p[k])}${s.length ? ` (did you mean ${s.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { column: String(p[k]), suggestions: s });
    }
    out[k] = col.meta.id;
  }
  return out;
}

/** The engine protocol, with column names instead of ids. */
export function protocolView(p: Record<string, unknown>, ds: CanonicalDataset | null): Record<string, unknown> {
  const nameOf = (id: unknown) => ds?.columns.find((c) => c.meta.id === id)?.meta.name ?? id;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(p)) {
    if (k === "splits") continue;
    out[k] = k === "groupColumn" || k === "timeColumn" ? nameOf(v) : typeof v === "bigint" ? v.toString() : v;
  }
  return out;
}

/** A training configuration file (path or object) (`readArtifact`). */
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

/** The same columns, with the same values. */
function sameCells(a: CanonicalDataset, b: CanonicalDataset): boolean {
  const other = new Map(b.columns.map((c) => [c.meta.name, c]));
  return a.rowIds.length === b.rowIds.length && a.columns.length === b.columns.length && a.columns.every((c) => {
    const o = other.get(c.meta.name);
    return !!o && c.valid.every((v, i) => v === o.valid[i] && (!v || String(cellValue(c, i)) === String(cellValue(o, i))));
  });
}

/** The validation data in the state of the training data: read alike, and prepared by the same steps with the values learned on the training data. */
async function validationOf(v: unknown, train: DatasetState, where: string, warnings: string[]): Promise<DatasetState> {
  const fp = train.prep?.kind === "fitted" ? train.prep.fitted : null;
  const trained = fp ? fp.inputSchema : train.ds.columns.map(trainedColumn);
  const like = readingOf(train);
  let d: Dataset;
  if (typeof v === "string") {
    d = await loadLike(v, like);
    const types = d.needsFixing ? [] : d.columns.flatMap((c) => trained.filter((t) => t.name === c.name && !alike(t.type, c.type) && c.missing < d.nRows).map((t) => ({ name: t.name, type: t.type })));
    if (types.length) d = await loadLike(v, like, types);
  } else {
    d = await asDataset(v, where, "validationData");
    const other = await readOtherwise(d, like, trained, alike);
    if (other) throw new SchemaMismatchError(`${where}: the validation data are not read as the training data were: “${other.columns[0]!.name}” is ${other.columns[0]!.here} here and ${other.columns[0]!.there} with the options of the training file. Load both with the same options: ${JSON.stringify(other.options)}.`, { columns: other.columns.map((c) => c.name), options: other.options });
  }
  const state = requireImported(d, "validation");
  const how = 'Give both as they were imported, with the steps in "script" (or make both with one script that splits the data).';
  if (!fp || !changedBy(fp).length) {
    const ops = state.prep?.kind === "fitted" ? changedBy(state.prep.fitted) : [];
    // What prepared the training data is lost (steps before a join): a value that is nothing like theirs tells that these are not prepared.
    const [far] = train.prep?.kind === "unknown" ? farColumns(rangesOf(trained, Object.fromEntries(train.ds.columns.map((c) => [c.meta.name, train.roles[c.meta.id] ?? "feature"]))), shownBy(state.ds), 10) : [];
    if (state.prep?.kind === "unknown" && state.prep.learned && train.prep?.kind === "unknown" && state.prep.learned.run !== train.prep.learned?.run) throw new PreprocessingStateError(`${where}: the validation data went through ${state.prep.learned.ops.join(", ")} with values of its own, not those learned on the training data: the scores would be wrong. ${how}`, { operations: state.prep.learned.ops });
    if (far) throw new PreprocessingStateError(`${where}: “${state.name}” is not prepared like the training data (${(train.prep as { reason: string }).reason}): ${far}. ${how}`, {});
    if (ops.length && !train.prep && !asImported(d, new Set(trained.map((c) => c.name)))) throw new PreprocessingStateError(`${where}: the validation data went through ${ops.join(", ")}, and the training data did not. ${how}`, { operations: ops });
    return state;
  }
  const dec = decideData(fp, { prep: state.prep, fingerprint: state.ds.fingerprint, shown: shownBy(state.ds) });
  if (dec.mode === "skip") return state;
  if (dec.why === "looks_prepared") throw new PreprocessingStateError(`${where}: “${state.name}” looks already prepared: ${dec.because}. Nothing says with which values, and the scores would be wrong with others than those of the training data. ${how}`, { columns: dec.columns });
  if (dec.mode === "refuse" && !asImported(d, new Set(trained.map((c) => c.name)))) throw new PreprocessingStateError(`${where}: the validation data went through ${dec.columns.join(", ")} with values of its own, not those learned on the training data: the scores would be wrong. ${how}`, { operations: dec.columns });
  const engine = await loadEngine();
  const { dataset } = await withArenaScope(engine, async () => applyFitted(engine, { ...fp, steps: fp.steps.slice(dec.from), ...(dec.from ? { inputSchema: [] } : {}) }, state.ds, { everyStep: true }));
  // Nothing says whether they are prepared, and it changes nothing (no missing value to fill, for example): they are used.
  if (dec.mode === "ask" && !sameCells(dataset, state.ds)) throw new PreprocessingStateError(`${where}: the training data went through ${changedBy(fp).join(", ")}, and SpinoML cannot tell whether “${state.name}” did too. ${how}`, { operations: changedBy(fp) });
  if (dec.because) warnings.push(`In “${state.name}”, ${dec.because}: it may be prepared already, and SpinoML prepared it again. Give the validation data as they were before any preparation.`);
  return { ...state, ds: dataset };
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

/** Everything a training needs. */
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
  /** The script of the training, as a script file's object. */
  script: Record<string, unknown> | null;
  prep: TrainingPreprocessing;
  /** Messages for `run.warnings` (training configuration, preprocessing that cannot be kept). */
  warnings: string[];
  blockers: Blocker[];
  onProgress: ((p: TrainingProgress) => void) | null;
}

/**
 * The training's choices from the arguments. `target`: a name or 0-based index; `null`: no
 * target; `undefined`: the training configuration's target, else the dataset's target role.
 */
export async function prepareTraining(spec: AlgorithmSpec, params: Record<string, unknown>, target: unknown, data: unknown, options: unknown, where: string): Promise<PreparedTraining> {
  const o = checkKeys(options, TRAIN_KEYS, where, "option", where.endsWith(".search") ? [...SEARCH_OPTION_NAMES, "signal"] : ["checkpoint", "resumeFrom", "signal"]);
  const warnings: string[] = [];
  const d = await asDataset(data, where, "data");
  let train = requireImported(d, "training");
  // Nobody else reads what the reading of a path has to say.
  if (typeof data === "string") warnings.push(...d.warnings);
  const ds = train.ds;
  // A training configuration first; explicit options win.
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
    // The roles of its columns, unless the data or the options say otherwise.
    const asked = (o.features as { include?: unknown[] } | undefined)?.include ?? [];
    for (const [name, role] of Object.entries(cfg.roles ?? {}) as Array<[string, Role]>) {
      const id = idOf(name);
      if (!id) problems.push(`${role} column "${name}"`);
      else if (!Object.values(train.roles).includes(role) && !asked.includes(name) && target !== name) train = { ...train, roles: { ...train.roles, [id]: role } };
    }
    for (const k of ["groupColumn", "timeColumn"] as const) {
      const name = cfg.protocol[k];
      if (typeof name !== "string") continue;
      const id = idOf(name);
      cfg = { ...cfg, protocol: { ...cfg.protocol, [k]: id ?? undefined } };
      if (!id && o.protocol === undefined && o.validationData === undefined) problems.push(`protocol column "${name}"`);
    }
    if (o.validationData === undefined && cfg.validation.mode === "dataset") problems.push(`validation dataset "${cfg.validation.datasetName ?? "?"}" (give validationData)`);
    warnings.push(problems.length ? `Training configuration loaded; not found: ${problems.join("; ")}.` : "Training configuration loaded.");
    // It holds the choices of a training, not the settings of its model: said when they differ.
    const there = cfg.model?.algorithmId === spec.id && !where.endsWith(".search") ? cfg.model.params : undefined;
    const here = JSON.parse(JSON.stringify(resolveParams(spec.params, params as ParamValues), (_k, v: unknown) => (typeof v === "bigint" ? v.toString() : v))) as Record<string, unknown>;
    const others = Object.keys(there ?? {}).filter((k) => k in here && k !== "seed" && JSON.stringify(here[k]) !== JSON.stringify(there![k]));
    if (others.length) warnings.push(`The model of this training configuration had other settings: ${others.map((k) => `${k} ${JSON.stringify(there![k])} (${JSON.stringify(here[k])} here)`).join(", ")}. A training configuration does not hold them: give them to the model, or save them with model.saveConfig.`);
  }
  // Target.
  let targetId: string | null;
  if (target === undefined) {
    const fromCfg = cfg?.target ? (ds.columns.find((c) => c.meta.name === cfg!.target)?.meta.id ?? null) : cfg ? null : undefined;
    targetId = fromCfg !== undefined ? fromCfg : (ds.columns.find((c) => train.roles[c.meta.id] === "target")?.meta.id ?? null);
  } else if (target === null) targetId = null;
  else targetId = columnOf(ds, target, where, "the target");
  // K-means, isolation forest: they learn without a target. The one given is only compared with what they find.
  const truthId = spec.needsTarget ? null : targetId;
  if (truthId) targetId = null;
  // Task.
  const askedTask: unknown = o.task ?? cfg?.task ?? "auto";
  if (askedTask !== "auto" && askedTask !== "regression" && askedTask !== "classification") throw new OptionError(`${where}: "task" is "auto", "regression" or "classification".`, { option: "task" });
  const targetCol = targetId ? ds.columns.find((c) => c.meta.id === targetId)! : null;
  // A whole number can be a quantity or a class: the model says which, when it does only one of the two.
  const decides = askedTask === "auto" && targetCol?.meta.storedType === "Integer" && !spec.resolveTask && (spec.family === "regression" || spec.family === "classification");
  const taskOpt = decides ? (spec.family as "regression" | "classification") : askedTask;
  const task = taskInForce(targetCol, taskOpt === "auto" ? null : taskOpt);
  // Features, as a ColumnSelector.
  let selector: ColumnSelector = { mode: "exclude", explicit: [], rules: [] };
  if (o.features !== undefined && o.features !== null) {
    const f = checkKeys(o.features, ["include", "exclude"], where, '"features" key');
    if (f.include !== undefined && f.exclude !== undefined) throw new OptionError(`${where}: "features" takes "include" or "exclude", not both.`, { option: "features" });
    const list = f.include ?? f.exclude;
    if (!Array.isArray(list)) throw new OptionError(`${where}: "features" is { include: [columns] } or { exclude: [columns] }.`, { option: "features" });
    const ids = list.map((c) => columnOf(ds, c, where, "a feature"));
    if (f.include !== undefined && targetId && ids.includes(targetId)) throw new OptionError(`${where}: the target “${targetCol!.meta.name}” cannot be a feature.`, { option: "features" });
    // One column has one role: as a feature, it would no longer weigh, group or order the rows.
    const special = f.include !== undefined ? ids.find((id) => ["weight", "group", "time", "stratify"].includes(train.roles[id] ?? "feature")) : undefined;
    if (special) throw new OptionError(`${where}: “${ds.columns.find((c) => c.meta.id === special)!.meta.name}” has the role "${train.roles[special]}", so it cannot be a feature too. Leave it out of features.include, or give it the role "feature" with setRoles.`, { option: "features" });
    selector = { mode: f.include !== undefined ? "include" : "exclude", explicit: ids, rules: [] };
  } else if (cfg && cfg.features.length) {
    const ids = cfg.features.flatMap((n) => ds.columns.filter((c) => c.meta.name === n).map((c) => c.meta.id));
    selector = { mode: "include", explicit: ids, rules: [] };
  }
  const roles = experimentRolesCore(ds, truthId ? { ...train.roles, [truthId]: "exclude" } : train.roles, targetId, selector);
  const featureIds = Object.entries(roles).filter(([, r]) => r === "feature").map(([k]) => k);
  // Validation and protocol.
  let validation: DatasetState | null = null;
  if (o.validationData !== undefined && o.validationData !== null) {
    if (o.protocol !== undefined) throw new OptionError(`${where}: give "validationData" or "protocol", not both (a validation dataset is the evaluation).`, { option: "protocol" });
    validation = await validationOf(o.validationData, train, where, warnings);
  }
  const base: EvaluationProtocol = cfg ? ({ ...DEFAULT_PROTOCOL, ...(cfg.protocol as Partial<EvaluationProtocol>) } as EvaluationProtocol) : { ...DEFAULT_PROTOCOL, ...(spec.needsTarget ? {} : { kind: "none" as const }) };
  const protocol = protocolOf(o.protocol, ds, base, where);
  const given = o.script !== undefined ? o.script : cfg?.script;
  // What the protocol and the task need, said before anything runs.
  const roleOf = (r: string) => ds.columns.find((c) => train.roles[c.meta.id] === r);
  if (protocol.kind === "group_kfold" && !protocol.groupColumn && !roleOf("group")) throw new OptionError(`${where}: "group_kfold" needs the column of the groups: protocol: { kind: "group_kfold", groupColumn: "…" }.`, { option: "protocol.groupColumn" });
  if ((protocol.kind === "temporal" || protocol.kind === "time_series_cv") && !protocol.timeColumn && !roleOf("time")) throw new OptionError(`${where}: "${protocol.kind}" needs the column of the dates: protocol: { kind: "${protocol.kind}", timeColumn: "…" }.`, { option: "protocol.timeColumn" });
  if (task === "regression" && targetCol && (targetCol.meta.storedType === "Text" || targetCol.meta.storedType === "Categorical") && !given) throw new OptionError(`${where}: the target “${targetCol.meta.name}” is a text, and a regression predicts a number. For a class, use a classification model, or task: "classification".`, { option: "task" });
  const useless = uselessOptions(spec, params as ParamValues, task, where.endsWith(".search") ? ["*"] : []);
  if (useless.length) throw new OptionError(`${where}: ${useless.join(" ")}`, { options: useless });
  if (params.optimizer === "adadelta" && Number(params.learningRate ?? 0.001) < 0.1) warnings.push("adadelta needs a larger learning rate than the default 0.001: 1 is usual (learningRate: 1).");
  const seed = o.seed !== undefined ? seedText(o.seed, where) : cfg ? (/^\d+$/.test(String(cfg.seed ?? "0").trim()) ? String(cfg.seed ?? "0").trim() : "0") : "0";
  // The script (the training configuration's, unless another one is given) and the dataset's own preprocessing.
  let pipeline: Pipeline | null = null;
  let script: Record<string, unknown> | null = null;
  if (given !== undefined && given !== null) {
    const sc = given instanceof DataScript ? given : typeof given === "string" ? await DataScript.load(given) : await DataScript.fromJSON(given as object);
    script = sc.toJSON() as unknown as Record<string, unknown>;
    pipeline = pipelineForTraining(sc, d, `${where} (script)`);
    const nameOf = (id: string) => ds.columns.find((c) => c.meta.id === id)?.meta.name ?? id;
    const twice = pipeline.steps.filter((st) => st.enabled && st.columns.explicit.length && train.prep?.kind === "fitted" && changedBy(train.prep.fitted).includes(st.opId) && train.prep.fitted.steps.some((x) => x.opId === st.opId && st.columns.explicit.some((id) => x.columnNames.includes(nameOf(id)))));
    if (twice.length) warnings.push(`“${train.name}” already went through ${[...new Set(twice.map((st) => st.opId))].join(", ")}, and the script does it a second time. To do it once, train on the data as imported.`);
  }
  const prep = preprocessingOf(train.prep);
  if (prep.unknown) warnings.push(t("training.prepUnknown", { reason: prep.unknown }));
  const root = stateOf(importedFrom(d));
  if (targetCol && train.prep && !root.prep && !asImported(d, new Set([targetCol.meta.name]))) warnings.push(`The steps that ran on “${train.name}” before the training changed the values of the target "${targetCol.meta.name}": the predictions and the metrics are in its new unit, not in the one of the file.`);
  // Steps that learn values, or make rows from others. Leaving rows out by a rule, or filling with a given value, learns nothing.
  const learning = prep.fitted?.steps.filter((st) => (st.state !== null && st.params.strategy !== "constant") || st.opId === "smote") ?? null;
  if (train.explorationFit && !validation && protocol.kind !== "none" && (!learning || learning.length)) {
    const learned = [...new Set(learning?.map((st) => st.opId))].join(", ");
    warnings.push(`“${train.name}” was prepared with values learned from every row${learned ? ` (${learned})` : ""}, those of the test included: the scores can be a little too good. Give these steps as "script" to learn them from the training rows only.`);
  }
  // What stops the training. With a script, its steps turn the columns into numbers.
  const blockers = trainBlockersCore({
    fromScript: pipeline !== null,
    algorithm: spec,
    targetId,
    task,
    featureIds,
    nonNumeric: pipeline ? [] : nonNumericColumns(ds, featureIds),
  });
  // A validation dataset without the weights, the groups or a column left out: nothing reads them there.
  const read = namedIn(pipeline?.steps.map((st) => [st.columns.explicit, st.params]) ?? []);
  const optional = (id: string) => !["feature", "target"].includes(roles[id] ?? "feature") && id !== truthId && !read.has(id) && !read.has(ds.columns.find((c) => c.meta.id === id)!.meta.name);
  const built = await buildExperimentCore({ dataset: ds, roles, algorithmId: spec.id, params, task, protocol, seed, validation: validation?.ds ?? null, optional }).catch((e: unknown) => {
    // The validation dataset does not have the training dataset's columns or types.
    if (validation && e instanceof Error && e.constructor === Error) throw new SchemaMismatchError(`${where}: ${e.message} Give the same types to both datasets when you load them.`, {});
    throw e;
  });
  warnings.push(...built.warnings);
  const config: ExperimentConfig = { ...built.config };
  if (o.baselines !== undefined) {
    if (typeof o.baselines !== "boolean") throw new OptionError(`${where}: "baselines" is true or false.`, { option: "baselines" });
    config.baselines = o.baselines;
  }
  if (o.permutationImportance !== undefined && o.permutationImportance !== null && o.permutationImportance !== false) {
    const pi = checkKeys(o.permutationImportance === true ? {} : o.permutationImportance, ["nRepeats", "scoring", "seed"], where, '"permutationImportance" key');
    if (pi.nRepeats !== undefined && !(typeof pi.nRepeats === "number" && Number.isInteger(pi.nRepeats) && pi.nRepeats >= 1)) throw new OptionError(`${where}: "permutationImportance.nRepeats" is a whole number ≥ 1.`, {});
    if (task !== "regression" && task !== "classification") throw new OptionError(`${where}: "permutationImportance" measures how much a prediction loses, so it needs a target.`, { option: "permutationImportance" });
    const scorings = SCORINGS[task];
    if (pi.scoring !== undefined && !scorings.includes(pi.scoring as string)) throw new OptionError(`${where}: "permutationImportance.scoring" is one of ${scorings.map((x) => `"${x}"`).join(", ")} for a ${task} (got ${JSON.stringify(pi.scoring)}).`, { option: "permutationImportance.scoring" });
    config.permutationImportance = { ...(pi.nRepeats !== undefined ? { nRepeats: pi.nRepeats as number } : {}), ...(pi.scoring !== undefined ? { scoring: pi.scoring as never } : {}), ...(pi.seed !== undefined ? { seed: seedText(pi.seed, where, "permutationImportance.seed") } : {}) };
  }
  const input: ExperimentInput = { ...built.input, ...(pipeline ? { pipeline } : {}), ...(truthId ? { truthId } : {}), ...(validation ? { validationName: validation.name } : {}) };
  if (o.onProgress !== undefined && typeof o.onProgress !== "function") throw new OptionError(`${where}: "onProgress" is a function.`, { option: "onProgress" });
  return { input, config, evalLabel: built.evalLabel, dataset: built.dataset, train, validation, spec, targetId, featureIds, taskChoice: taskOpt, protocol, seed, script, prep, warnings, blockers, onProgress: (o.onProgress as PreparedTraining["onProgress"]) ?? null };
}

/** `Model.preflight`: what would stop this training or deserves attention (nothing runs). */
export interface PreflightReport {
  ok: boolean;
  /** What stops the training. */
  blockers: Blocker[];
  /** The problems of the dataset (target, missing values, scales, imbalance, size). */
  datasetProblems: Array<{ id: string; text: string }>;
  /** The memory estimate and its warning (null below the size warnings). */
  memory: { size: string; warning: string | null };
  task: "regression" | "classification" | "unsupervised" | null;
}

export async function preflightOf(p: PreparedTraining): Promise<PreflightReport> {
  const ex = await loadEngine();
  const ds = p.train.ds;
  const problems = freeAfter(ex, () => trainProblemsCore(ds, ex, { features: p.featureIds, target: p.targetId, scaleSensitive: p.spec.scaleSensitive ?? false }));
  const targetCol = p.targetId ? ds.columns.find((c) => c.meta.id === p.targetId)! : null;
  return {
    ok: p.blockers.length === 0,
    blockers: p.blockers.map((b) => ({ ...b })),
    datasetProblems: problems.map((x) => ({ id: x.id, text: x.text })),
    memory: memoryNoteCore(ds),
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
