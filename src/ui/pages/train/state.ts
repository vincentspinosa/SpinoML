/**
 * Train page state (UI plan U8, MVP plan M3 layout: a Model section and a Data section).
 * Built on the algorithm registry and `runExperiment` (job `experiment.run`): no per-algorithm code.
 * - Model: algorithm (grouped by task, filtered by the detected task, "show all" toggle), target
 *   (explicit; a target-like name is only suggested), task type (an Integer target needs an
 *   explicit choice — audit 0.5), features (ColumnSelector, from the workspace roles),
 *   parameters (ParamForm; values remembered per algorithm).
 * - Data: the training dataset (any session dataset, partitions included — D8) and validation:
 *   split / cross-validate it (the engine's protocols), or a separate validation dataset (the
 *   engine's `predefined` protocol on the two datasets joined row-wise, row ids kept apart — D7).
 * - Pre-flight checklist with fixes that add a step to the Preprocess script.
 * - Fit: one background job with progress and Cancel; the result stays in the store.
 */
import { parseModelFile, type SpinomlModelFile } from "../../../models/bundle";
import type { MetricsReportFile, ModelOutputsFile } from "../../../registry/formats";
import type { ImportedItem } from "../../../registry/navigate";
import { addRecord, saveAuto, saveExplicit, type SessionRecord, type NewRecord } from "../../../registry/store";
import { ARTIFACT_FORMAT_VERSION, modelJsonText, type ModelConfigFile, type TrainingConfigFile } from "../../../registry/formats";
import { buildModelFileV2 } from "../../../evaluation/model-file";
import { metricsReportFile, outputsFile, modelConfigFileCore, trainingConfigFileCore, type TrainingChoices } from "../../../app-core/training-files";
import { toast } from "../../store/notifications";
import { computed, signal } from "@preact/signals";
import { getAlgorithm, hasAlgorithm, listAlgorithms, type AlgorithmSpec, type ResolvedTask } from "../../../models/registry";
import { runExperiment, type EvaluationProtocol, type ExperimentConfig, type ExperimentInput, type ExperimentResult } from "../../../evaluation/protocol";
import { resolveSelector, type ColumnSelector } from "../../../pipeline/selector";
import { schemaOf } from "../../../pipeline/schema";
import type { CanonicalDataset, ColumnData } from "../../../dataset/types";
import type { Role, RoleMap } from "../../../workspace/roles";
import type { DatasetEntry } from "../../../workspace/workspace";
import type { FittedPipeline } from "../../../pipeline/fitted";
import { createDataset } from "../../../dataset/canonical";
import type { ParamValues } from "../../../core/params";
import { workspace, defaultDatasetId } from "../../store/workspace";
import { wasmExports } from "../../store";
import { modelDefaultKey, normalizeValues, paramDefaults, recordUse, trainingDefaultKey } from "../../../remembered/store";
import { getSlot, sessionRecords } from "../../../registry/store";
import { contentHash } from "../../../registry/canonical";
import { submit, EngineUnavailableError, type Job } from "../../jobs";
import type { Detected, AutomationValue } from "../../components/AutomationField";
import { gridCandidates, searchableParams, suggestDimension, validateSearchSpace, runSearch, type Dimension, type SearchOutcome, type SearchSpace, type SearchConfig } from "../../../search/experiment-search";
import { createResumeSession, parseCheckpoint, serializeCheckpoint, hashNumbers, type TrainingCheckpoint } from "../../../engine/mlp-checkpoint";
import { downloadBlob, readBytes, safeNamePart } from "../../download";
import {
  activeSpaceOf,
  algorithmFits,
  ANSWERS,
  foldsPerCandidateOf,
  spaceForCore,
  type SpaceEntry,
  buildExperimentCore,
  answerTask,
  checkpointFileName,
  detectTask,
  experimentRolesCore,
  fittingTargets,
  isPausable,
  joinForValidation,
  nonNumericColumns,
  preprocessingOf,
  targetSuggestions,
  trainingKey,
  type PredictAnswer,
  type TrainingPreprocessing,
} from "../../../app-core/training";
import { taskInForce, trainBlockersCore, type Blocker } from "../../../app-core/preflight";
export { algorithmFits, ANSWERS, answerTask, checkpointFileName, detectTask, fittingTargets, isPausable, joinForValidation, preprocessingOf, targetSuggestions, trainingKey, type PredictAnswer, type TrainingPreprocessing };
import "../../../models/specs";
import "../../../metrics/specs";

// ── Model section ────────────────────────────────────────────────────────

export const algorithmId = signal<string | null>(null);
/** Parameter values per algorithm (kept when switching back and forth — audit 5.1.5). */
export const paramsByAlgorithm = signal<Record<string, ParamValues>>({});
export const targetChoice = signal<string | null | undefined>(undefined);
export const taskChoice = signal<AutomationValue<"regression" | "classification">>({ mode: "auto", value: null });
export const featureSelector = signal<ColumnSelector>({ mode: "exclude", explicit: [], rules: [] });

// ── Data section ─────────────────────────────────────────────────────────

/** Training dataset (null: the active dataset). */
export const trainDatasetId = signal<string | null>(null);
/** "Import a file…" from Train [D8]: after the import, back to Train with it as the training or validation data. */
export const returnToTrain = signal<"train" | "validation" | null>(null);
export type ValidationMode = "split" | "dataset";
export const validationMode = signal<ValidationMode>("split");
export const validationDatasetId = signal<string | null>(null);
export const protocol = signal<EvaluationProtocol>({ kind: "holdout", test: 0.2, stratify: true, shuffle: true, nFolds: 5, nRepeats: 3 });

export interface TrainData {
  entry: DatasetEntry;
  dataset: CanonicalDataset;
  roles: RoleMap;
}

function activeOf(e: DatasetEntry): CanonicalDataset {
  return (e.versions.find((v) => v.version === e.activeVersion) ?? e.versions[e.versions.length - 1]!).dataset;
}

export const trainData = computed<TrainData | null>(() => {
  const ws = workspace.value;
  const id = trainDatasetId.value && ws.datasets.has(trainDatasetId.value) ? trainDatasetId.value : defaultDatasetId(ws);
  const e = id ? ws.datasets.get(id) : undefined;
  return e ? { entry: e, dataset: activeOf(e), roles: e.roles } : null;
});

// ── Target and task ──────────────────────────────────────────────────────

/** The target: the user's choice, else the column whose workspace role is "target" (set by the user), else none. */
export const targetId = computed<string | null>(() => {
  const d = trainData.value;
  if (!d) return null;
  const c = targetChoice.value;
  if (c !== undefined) return c && d.dataset.columns.some((x) => x.meta.id === c) ? c : null;
  return d.dataset.columns.find((x) => d.roles[x.meta.id] === "target")?.meta.id ?? null;
});

export function targetColumn(d: TrainData | null, id: string | null): ColumnData | null {
  return d && id ? (d.dataset.columns.find((c) => c.meta.id === id) ?? null) : null;
}

/** Task detected from the target type. An Integer target is ambiguous (counts or classes?). */
export const detectedTask = computed<Detected<"regression" | "classification"> | null>(() => {
  const col = targetColumn(trainData.value, targetId.value);
  return col ? detectTask(col) : null;
});

/** Task in force: the user's choice, else the detection — none while an Integer target awaits a choice. */
export const task = computed<"regression" | "classification" | "unsupervised" | null>(() => {
  if (!targetId.value) return "unsupervised";
  const c = taskChoice.value;
  return taskInForce(targetColumn(trainData.value, targetId.value), c.mode === "manual" && c.value ? c.value : null);
});

// ── "What do you want to predict?" (Plan MVP Improvement §0, M6.3) ─────────

/** The answer (null: none given — every model is shown). */
export const predictAnswer = signal<PredictAnswer | null>(null);

/** Answers the training dataset allows (all of them without a dataset). */
export const possibleAnswers = computed<PredictAnswer[]>(() => {
  const d = trainData.value;
  return d ? ANSWERS.filter((a) => a === "none" || fittingTargets(d.dataset, a).length > 0) : [...ANSWERS];
});

/** Choose an answer: the task follows, and a target that no longer fits is replaced by one that does. */
export function setAnswer(a: PredictAnswer | null): void {
  predictAnswer.value = a;
  if (a === null) return;
  if (a === "none") {
    targetChoice.value = null;
    taskChoice.value = { mode: "auto", value: null };
    return;
  }
  taskChoice.value = { mode: "manual", value: a === "number" ? "regression" : "classification" };
  const d = trainData.value;
  if (!d) return;
  const fits = fittingTargets(d.dataset, a).map((c) => c.meta.id);
  if (targetId.value && fits.includes(targetId.value)) return;
  const suggested = targetSuggestions(d.dataset).find((id) => fits.includes(id));
  targetChoice.value = suggested ?? fits[0] ?? null;
}

// ── Algorithms ───────────────────────────────────────────────────────────

export const algorithms = computed<AlgorithmSpec[]>(() => listAlgorithms());

/** The models the answer allows; "Show all models" (no answer): every model, with or without a dataset. */
export const visibleAlgorithms = computed<AlgorithmSpec[]>(() => {
  const ans = predictAnswer.value;
  return ans ? algorithms.value.filter((a) => algorithmFits(a, answerTask(ans))) : algorithms.value;
});

export const algorithm = computed<AlgorithmSpec | null>(() => (algorithmId.value && hasAlgorithm(algorithmId.value) ? getAlgorithm(algorithmId.value) : null));

export function setParams(id: string, values: ParamValues): void {
  paramsByAlgorithm.value = { ...paramsByAlgorithm.value, [id]: values };
}

// ── Roles for the experiment ─────────────────────────────────────────────

/** Workspace roles with the chosen target, and the features chosen in the selector (others excluded). */
export const experimentRoles = computed<RoleMap | null>(() => {
  const d = trainData.value;
  return d ? experimentRolesCore(d.dataset, d.roles, targetId.value, featureSelector.value) : null;
});

export const featureIds = computed<string[]>(() => {
  const r = experimentRoles.value;
  return r ? Object.entries(r).filter(([, v]) => v === "feature").map(([k]) => k) : [];
});

/** Selected features the models cannot take as they are (text, categories, dates). */
export const nonNumericFeatures = computed<ColumnData[]>(() => {
  const d = trainData.value;
  return d ? nonNumericColumns(d.dataset, featureIds.value) : [];
});

/** "Leave them out": remove columns from the features. */
export function excludeFeatures(ids: readonly string[]): void {
  const s = featureSelector.value;
  featureSelector.value = s.mode === "exclude" ? { ...s, explicit: [...new Set([...s.explicit, ...ids])] } : { ...s, explicit: s.explicit.filter((x) => !ids.includes(x)) };
}

// ── Validation dataset (D7) ──────────────────────────────────────────────

// ── Preprocessing kept with the model ───────────────────────────────────

// ── Pre-flight ───────────────────────────────────────────────────────────

export type { Blocker };

/** What stops the fit (each with what to do); warnings are the status checks shown beside them. */
export const blockers = computed<Blocker[]>(() => {
  const d = trainData.value;
  return trainBlockersCore({
    datasetName: d ? d.entry.name : null,
    needsFixing: !!d?.entry.needsFixing,
    algorithm: algorithm.value,
    targetId: targetId.value,
    task: task.value,
    featureIds: featureIds.value,
    nonNumeric: nonNumericFeatures.value,
    validationMissing: validationMode.value === "dataset" && !validationDatasetId.value,
  });
});

// ── Fit ──────────────────────────────────────────────────────────────────

export interface FitState {
  status: "running" | "done" | "failed" | "cancelled" | "paused";
  /** This fit reports checkpoints and can pause (MLP trained in epochs). */
  pausable?: boolean;
  job: Job<ExperimentResult> | null;
  progress: { stage: string; done: number; total: number; label?: string } | null;
  /** Loss history so far (MLP): the live loss curve. */
  loss: number[] | null;
  result: ExperimentResult | null;
  error: string | null;
  /** What the result was trained on (for exports and the result ↔ data link). */
  datasetName: string;
  dataset: CanonicalDataset | null;
  startedAt: number;
  /** Names of the evaluation sets in this result ("test", or "validation" for a validation dataset). */
  evalLabel: Record<string, string>;
  /** The preprocessing that made the training dataset (kept in the model file). */
  preprocessing?: TrainingPreprocessing;
  /** Start of training: the configuration was not saved again (identical to the explicit save at this time) [D13]. */
  configSkippedSameAs?: string | null;
}

export const fitState = signal<FitState | null>(null);

// ── Model configuration, Save Model, session registry (MVP plan M3, 2.2) ──────────

const MODEL_KEY = "train/model";

/** The Model section as a file: algorithm, settings, task, target and features by name, validation. */
/** What Create Model and Train a Model show now, for the configuration files. */
function choices(): TrainingChoices {
  const a = algorithm.value;
  const d = trainData.value;
  const tc = taskChoice.value;
  return {
    algorithm: a,
    params: a ? paramsInForce(a) : {},
    task: tc.mode === "manual" && tc.value ? tc.value : "auto",
    dataset: d?.dataset ?? null,
    datasetName: d?.entry.name ?? null,
    targetId: targetId.value,
    featureIds: d ? featureIds.value : [],
    protocol: protocol.value,
    validation: validationMode.value === "dataset" ? { mode: "dataset", datasetName: workspace.value.datasets.get(validationDatasetId.value ?? "")?.name ?? null } : { mode: "split" },
    answer: predictAnswer.value,
    seed: trainSeed.value,
    checkpointEveryEpochs: checkpointEveryEpochs.value,
    search: { strategy: searchStrategy.value, iterations: searchIterations.value, metric: searchMetric.value, spaces: a ? (searchSpaces.value[a.id] ?? {}) : {} },
  };
}

export function modelConfigFile(): ModelConfigFile | null {
  return modelConfigFileCore(choices());
}

function modelRecord(cfg: ModelConfigFile): Omit<NewRecord, "how"> {
  const d = trainData.value;
  // createdAt is not part of the content (the same configuration saved twice is the same element).
  const { createdAt: _c, ...content } = cfg;
  return {
    type: "model",
    source: { page: "train", datasetName: d?.entry.name ?? null, datasetFingerprint: d?.dataset.fingerprint ?? null },
    title: cfg.target ? `${cfg.algorithmLabel} — ${cfg.target}` : cfg.algorithmLabel,
    facts: [
      { label: "Algorithm", value: cfg.algorithmLabel },
      { label: "Task", value: cfg.task },
      { label: "Features", value: String(cfg.features.length) },
    ],
    slots: { config: content },
  };
}

/** Save Model [D13]: keeps this configuration in the session (identical consecutive saves: once). */
/**
 * Save the model to the session (the three buttons of Model Creation). Null when this exact model is
 * already in the session; if that earlier copy was deleted since, it is saved again.
 */
export async function saveModel(): Promise<SessionRecord | null> {
  const cfg = modelConfigFile();
  if (!cfg) throw new Error("Choose a model first.");
  const rec = modelRecord(cfg);
  let r = await saveExplicit(MODEL_KEY, rec);
  if (!r) {
    const hash = await contentHash(rec.slots);
    if (!sessionRecords.value.some((x) => x.type === "model" && x.contentHash === hash)) r = await addRecord({ ...rec, how: "manual" });
  }
  if (r) savedIds.model = r.id;
  return r;
}

/** Session ids of the model and training configuration last saved (the Create & Train main element references them). */
const savedIds: { model: string | null; config: string | null } = { model: null, config: null };

// ── Training configuration (Plan MVP Improvement §0: dataset, target, features, evaluation, search, seed) ──

/** Seed of the training (a Training configuration input, default 0). */
export const trainSeed = signal("0");

const CONFIG_KEY = "train/config";

export function trainingConfigFile(): TrainingConfigFile | null {
  return trainingConfigFileCore(choices());
}

function trainingConfigRecord(cfg: TrainingConfigFile): Omit<NewRecord, "how"> {
  const d = trainData.value;
  const { createdAt: _c, ...content } = cfg;
  return {
    type: "trainingConfig",
    source: { page: "train", datasetName: d?.entry.name ?? null, datasetFingerprint: d?.dataset.fingerprint ?? null },
    title: `Training config — ${cfg.datasetName}${cfg.target ? ` → ${cfg.target}` : ""}`,
    facts: [
      { label: "Dataset", value: cfg.datasetName },
      { label: "Target", value: cfg.target ?? "none" },
      { label: "Evaluation", value: cfg.validation.mode === "dataset" ? `dataset ${cfg.validation.datasetName ?? "?"}` : String(cfg.protocol.kind ?? "holdout") },
    ],
    slots: { config: content },
  };
}

/** Save Training Configuration (identical consecutive saves: once). */
export async function saveTrainingConfig(): Promise<SessionRecord | null> {
  const cfg = trainingConfigFile();
  if (!cfg) throw new Error("Choose a dataset first.");
  const r = await saveExplicit(CONFIG_KEY, trainingConfigRecord(cfg));
  if (r) savedIds.config = r.id;
  return r;
}

/** "Save Model and Training Config": both, each skipped when unchanged since its last save. */
export async function saveModelAndConfig(): Promise<{ model: SessionRecord | null; config: SessionRecord | null }> {
  return { model: await saveModel(), config: await saveTrainingConfig() };
}

/** Fill the Training configuration from a file; returns what could not be matched. */
export function applyTrainingConfig(cfg: TrainingConfigFile): string[] {
  const problems: string[] = [];
  const ds = [...workspace.value.datasets.values()].find((e) => e.name === cfg.datasetName);
  if (ds) trainDatasetId.value = ds.id;
  else problems.push(`dataset "${cfg.datasetName}"`);
  const d = trainData.value;
  const idOf = (name: string) => d?.dataset.columns.find((c) => c.meta.name === name)?.meta.id ?? null;
  if (cfg.answer) predictAnswer.value = cfg.answer as PredictAnswer;
  taskChoice.value = cfg.task === "auto" ? { mode: "auto", value: null } : { mode: "manual", value: cfg.task };
  if (cfg.target) {
    const id = idOf(cfg.target);
    if (id) targetChoice.value = id;
    else problems.push(`target "${cfg.target}"`);
  } else targetChoice.value = null;
  const feats = cfg.features.map((n) => [n, idOf(n)] as const);
  const missing = feats.filter(([, id]) => !id).map(([n]) => n);
  if (missing.length) problems.push(`feature(s) ${missing.join(", ")}`);
  if (feats.length) featureSelector.value = { mode: "include", explicit: feats.flatMap(([, id]) => (id ? [id] : [])), rules: [] };
  protocol.value = { ...protocol.value, ...(cfg.protocol as Partial<EvaluationProtocol>) } as EvaluationProtocol;
  if (cfg.validation.mode === "dataset") {
    const v = [...workspace.value.datasets.values()].find((e) => e.name === cfg.validation.datasetName);
    if (v) {
      validationMode.value = "dataset";
      validationDatasetId.value = v.id;
    } else problems.push(`validation dataset "${cfg.validation.datasetName ?? "?"}"`);
  } else validationMode.value = "split";
  trainSeed.value = String(cfg.seed ?? "0");
  checkpointEveryEpochs.value = cfg.checkpointEveryEpochs ?? 0;
  searchStrategy.value = cfg.search?.strategy ?? "grid";
  searchIterations.value = cfg.search?.iterations ?? 10;
  searchMetric.value = cfg.search?.metric ?? "auto";
  if (cfg.model && cfg.search?.spaces) searchSpaces.value = { ...searchSpaces.value, [cfg.model.algorithmId]: cfg.search.spaces as Record<string, SpaceEntry> };
  return problems;
}

/** Training configuration values that do not depend on the dataset: the remembered values of "Training configuration". */
export function trainingDefaultValues(): Record<string, unknown> {
  return { protocol: { ...protocol.value }, validationMode: validationMode.value, seed: trainSeed.value, checkpointEveryEpochs: checkpointEveryEpochs.value, searchStrategy: searchStrategy.value, searchIterations: searchIterations.value, searchMetric: searchMetric.value };
}

export const SOFTWARE_TRAINING_DEFAULT: Record<string, unknown> = { protocol: { kind: "holdout", test: 0.2, stratify: true, shuffle: true, nFolds: 5, nRepeats: 3 }, validationMode: "split", seed: "0", checkpointEveryEpochs: 0, searchStrategy: "grid", searchIterations: 10, searchMetric: "auto" };

export function applyTrainingDefault(v: Record<string, unknown>): void {
  if (v.protocol && typeof v.protocol === "object") protocol.value = { ...protocol.value, ...(v.protocol as Partial<EvaluationProtocol>) } as EvaluationProtocol;
  if (v.validationMode === "split" || v.validationMode === "dataset") validationMode.value = v.validationMode;
  if (typeof v.seed === "string") trainSeed.value = v.seed;
  if (typeof v.checkpointEveryEpochs === "number") checkpointEveryEpochs.value = v.checkpointEveryEpochs;
  if (v.searchStrategy === "grid" || v.searchStrategy === "random") searchStrategy.value = v.searchStrategy;
  if (typeof v.searchIterations === "number") searchIterations.value = v.searchIterations;
  if (typeof v.searchMetric === "string") searchMetric.value = v.searchMetric;
}

/** Models offered by the Training configuration: the one being edited, then the models of this session. */
export const sessionModels = computed(() => sessionRecords.value.filter((r) => r.type === "model"));

/** Use a model of this session in the Training configuration (its algorithm and settings). */
export async function useSessionModel(recordId: string): Promise<string[]> {
  const cfg = (await getSlot(recordId, "config")) as ModelConfigFile | undefined;
  if (!cfg) throw new Error("This model has no configuration.");
  return applyModelConfig(cfg);
}

// ── Imports: Upload from the session / Upload JSON / Import and go to page (MVP plan M3.5, 2.3, 2.5) ──

/** A trained model loaded from a file: shown in the Model section, marked "trained". */
export const importedModel = signal<{ file: SpinomlModelFile; text: string; from: string } | null>(null);
/** Outputs and metrics loaded with it: shown in the Results panel. */
export const importedResults = signal<{ outputs: ModelOutputsFile | null; metrics: MetricsReportFile | null; from: string } | null>(null);

/** Fill the Model section from a configuration; returns what could not be matched on this dataset. */
export function applyModelConfig(cfg: ModelConfigFile): string[] {
  const problems: string[] = [];
  if (!hasAlgorithm(cfg.algorithmId)) return [`Algorithm "${cfg.algorithmId}" does not exist in this version.`];
  const a = getAlgorithm(cfg.algorithmId);
  algorithmId.value = a.id;
  const params: ParamValues = {};
  for (const [k, v] of Object.entries(cfg.params ?? {})) {
    const spec = a.params.find((p) => p.name === k);
    if (!spec) continue;
    params[k] = spec.type === "seed" && typeof v === "string" && /^\d+$/.test(v) ? BigInt(v) : v;
  }
  setParams(a.id, params);
  taskChoice.value = cfg.task === "auto" ? { mode: "auto", value: null } : { mode: "manual", value: cfg.task };
  const d = trainData.value;
  const idOf = (name: string) => d?.dataset.columns.find((c) => c.meta.name === name)?.meta.id ?? null;
  if (cfg.target) {
    const id = idOf(cfg.target);
    if (id) targetChoice.value = id;
    else problems.push(`target "${cfg.target}"`);
  }
  const feats = cfg.features.map((n) => [n, idOf(n)] as const);
  const missing = feats.filter(([, id]) => !id).map(([n]) => n);
  if (missing.length) problems.push(`feature(s) ${missing.join(", ")}`);
  // A model saved without a dataset (Model Creation) carries no data choices: the current ones stay.
  if (cfg.answer) predictAnswer.value = cfg.answer as PredictAnswer;
  if (!cfg.features.length && !cfg.target) return problems;
  featureSelector.value = { mode: "include", explicit: feats.flatMap(([, id]) => (id ? [id] : [])), rules: [] };
  if (cfg.protocol && typeof cfg.protocol === "object") protocol.value = { ...protocol.value, ...(cfg.protocol as Partial<EvaluationProtocol>) } as EvaluationProtocol;
  if (cfg.validation?.mode === "split") validationMode.value = "split";
  else if (cfg.validation?.mode === "dataset") {
    const v = [...workspace.value.datasets.values()].find((e) => e.name === cfg.validation.datasetName);
    if (v) {
      validationMode.value = "dataset";
      validationDatasetId.value = v.id;
    } else problems.push(`validation dataset "${cfg.validation.datasetName ?? "?"}"`);
  }
  return problems;
}

/** Items from a file: a configuration, a trained model (+ outputs + metrics), or a paused training. */
export async function importTrainItems(items: ImportedItem[], from: string): Promise<string> {
  const notes: string[] = [];
  const cfg = items.find((i) => i.format === "spinoml-model-config");
  if (cfg) {
    const miss = applyModelConfig(cfg.value as ModelConfigFile);
    notes.push(miss.length ? `Model configuration loaded; not found in this dataset: ${miss.join("; ")}.` : "Model configuration loaded.");
  }
  const tcfg = items.find((i) => i.format === "spinoml-training-config");
  if (tcfg) {
    const miss = applyTrainingConfig(tcfg.value as TrainingConfigFile);
    notes.push(miss.length ? `Training configuration loaded; not found: ${miss.join("; ")}.` : "Training configuration loaded.");
  }
  const model = items.find((i) => i.format === "spinoml-model");
  if (model) {
    const text = JSON.stringify(model.value);
    const file = await parseModelFile(text, "model.json");
    if (hasAlgorithm(file.manifest.algorithmId)) {
      algorithmId.value = file.manifest.algorithmId;
      const a = getAlgorithm(file.manifest.algorithmId);
      const params: ParamValues = {};
      for (const [k, v] of Object.entries(file.details?.params ?? {})) if (a.params.some((p) => p.name === k)) params[k] = v;
      setParams(a.id, params);
    }
    importedModel.value = { file, text, from };
    notes.push("This model appears to have already been trained. If training it again was your intended action, no worries ;)");
  }
  const outputs = items.find((i) => i.format === "spinoml-model-outputs");
  const metrics = items.find((i) => i.format === "spinoml-metrics-report");
  if (outputs || metrics) {
    importedResults.value = { outputs: (outputs?.value as ModelOutputsFile) ?? null, metrics: (metrics?.value as MetricsReportFile) ?? null, from };
    notes.push("Outputs and metrics shown in Results.");
  }
  const cp = items.find((i) => i.format === "spinoml-training-checkpoint");
  if (cp) {
    const c = cp.value as TrainingCheckpoint;
    savePaused({ checkpoint: c, label: c.label ?? "Paused training", datasetName: trainData.value?.entry.name ?? "", savedAt: c.createdAt ?? new Date().toISOString() });
    notes.push("Paused training loaded. Set the same model, data, target and features as when it was saved, then click Resume training.");
  }
  if (!notes.length) throw new Error("Nothing to load on Train in this element.");
  return notes.join(" ");
}

/** A finished (or paused) training in the session: the three files [D14], or the checkpoint so far [D10]. */
async function recordTraining(r: ExperimentResult | null, ds: CanonicalDataset | null, datasetName: string, evalLabel: Record<string, string>, paused?: { checkpoint: TrainingCheckpoint; loss: number[] | null }): Promise<void> {
  const a = algorithm.value;
  const fp = ds?.fingerprint ?? trainData.value?.dataset.fingerprint ?? null;
  const source = { page: "train", datasetName, datasetFingerprint: fp };
  try {
    if (paused) {
      const at = paused.checkpoint.partial?.state;
      const status = at ? `paused at epoch ${at.epoch} of ${at.epochs}` : "paused";
      await addRecord({
        type: "training",
        source,
        title: `${a?.label ?? "Model"} — ${datasetName}`,
        status,
        facts: [{ label: "Algorithm", value: a?.label ?? "?" }, { label: "Status", value: status }],
        slots: {
          checkpoint: paused.checkpoint,
          metrics: { format: "spinoml-metrics-report", formatVersion: ARTIFACT_FORMAT_VERSION, algorithmId: a?.id ?? "", task: "", protocol: protocol.value, datasetFingerprint: fp ?? "", evalSetNames: {}, summary: {}, baselineSummary: {}, splits: [], warnings: [], status: at ? { state: "paused", epoch: at.epoch, epochs: at.epochs } : { state: "paused", epoch: 0, epochs: 0 }, lossSoFar: paused.loss ?? [] },
        },
        how: "auto",
      });
      return;
    }
    if (!r) return;
    const cols = ds ? ds.columns.filter((c) => r.featureNames.includes(c.meta.name)).map((c) => ({ name: c.meta.name, type: c.meta.storedType, ...(c.meta.categories ? { categories: c.meta.categories } : {}) })) : [];
    const modelFile = getAlgorithm(r.algorithmId).supports.predictsNewData ? JSON.parse(modelJsonText(await buildModelFileV2(r, { inputColumns: cols, fittedPipeline: fitState.value?.preprocessing?.fitted ?? null }))) : null;
    const metrics = metricsReportFile(r, evalLabel);
    const main = Object.entries(r.summary).flatMap(([set, m]) => Object.entries(m).filter(([, v]) => v.mean !== null).map(([k, v]) => `${k} ${set}: ${Number(v.mean).toPrecision(4)}`))[0] ?? "—";
    const training = await addRecord({
      type: "training",
      source,
      title: `${getAlgorithm(r.algorithmId).label} — ${datasetName}`,
      status: "finished",
      facts: [{ label: "Algorithm", value: getAlgorithm(r.algorithmId).label }, { label: "Main metric", value: main }, { label: "Status", value: "finished" }],
      slots: { ...(modelFile ? { model: modelFile } : {}), outputs: outputsFile(r, evalLabel), metrics },
      how: "auto",
    });
    // The Create & Train main element (§2.1): it references the model, the training configuration and the result.
    await addRecord({
      type: "trainingRun",
      source,
      title: `${getAlgorithm(r.algorithmId).label} on ${datasetName}`,
      status: "finished",
      facts: [{ label: "Model", value: getAlgorithm(r.algorithmId).label }, { label: "Dataset", value: datasetName }, { label: "Main metric", value: main }],
      slots: { summary: { algorithmId: r.algorithmId, datasetName, mainMetric: main } },
      refs: { training: [training.id], ...(savedIds.model ? { model: [savedIds.model] } : {}), ...(savedIds.config ? { trainingConfig: [savedIds.config] } : {}) },
      how: "auto",
    });
  } catch (err) {
    // The session registry is a convenience: a failed write never fails the training.
    toast(`Not kept in this session: ${(err as Error).message}`, "warning");
  }
}

/** Models trained in this session (newest first): the Predict page offers them. */
export interface TrainedModel {
  id: string;
  label: string;
  datasetName: string;
  at: number;
  result: ExperimentResult;
  /** Columns the model reads (name, type, categories), for its model file. */
  inputColumns: Array<{ name: string; type: string; categories?: string[] }>;
  /** What it was trained on (charts that refit the model: learning curves, paths…). */
  dataset: CanonicalDataset | null;
  /** The preprocessing that made `dataset` from the data as imported (for its model file, not for refits). */
  preprocessing: FittedPipeline | null;
  experiment: { input: ExperimentInput; config: ExperimentConfig } | null;
}

export const trainedModels = signal<TrainedModel[]>([]);

function recordTrained(result: ExperimentResult, datasetName: string, ds: CanonicalDataset | null, experiment: { input: ExperimentInput; config: ExperimentConfig } | null, preprocessing: FittedPipeline | null): void {
  if (!getAlgorithm(result.algorithmId).supports.predictsNewData) return;
  const cols = ds ? ds.columns.filter((c) => result.featureNames.includes(c.meta.name)).map((c) => ({ name: c.meta.name, type: c.meta.storedType, ...(c.meta.categories ? { categories: c.meta.categories } : {}) })) : [];
  const label = `${getAlgorithm(result.algorithmId).label} — ${datasetName} (${new Date().toLocaleTimeString()})`;
  trainedModels.value = [{ id: `m${Date.now().toString(36)}${Math.random().toString(36).slice(2, 5)}`, label, datasetName, at: Date.now(), result, inputColumns: cols, dataset: ds, experiment, preprocessing }, ...trainedModels.value].slice(0, 20);
}

/** The training's seed (Training configuration). */
export function seedOfSettings(): string {
  return /^\d+$/.test(trainSeed.value.trim()) ? trainSeed.value.trim() : "0";
}

export async function buildExperiment(): Promise<{ input: ExperimentInput; config: ExperimentConfig; evalLabel: Record<string, string>; dataset: CanonicalDataset }> {
  const d = trainData.value!;
  const roles = experimentRoles.value!;
  const a = algorithm.value!;
  let validation: CanonicalDataset | null = null;
  if (validationMode.value === "dataset") {
    const ve = workspace.value.datasets.get(validationDatasetId.value!);
    if (!ve) throw new Error("The validation dataset is no longer in the session.");
    validation = activeOf(ve);
  }
  return buildExperimentCore({ dataset: d.dataset, roles, algorithmId: a.id, params: paramsInForce(a), task: task.value, protocol: protocol.value, seed: seedOfSettings(), validation });
}

/** The algorithm's settings in force: its default (remembered values), then this page's changes. */
export function paramsInForce(a: AlgorithmSpec): ParamValues {
  return { ...paramDefaults(modelDefaultKey(a.id), a.params), ...(paramsByAlgorithm.value[a.id] ?? {}) };
}

let lastExperiment: { input: ExperimentInput; config: ExperimentConfig } | null = null;

// ── Pause / resume (MLP, engines plan F-50 / MVP D10) ─────────────────────

/** The MLP trained in epochs can pause (not full-batch L-BFGS, not a single epoch). */
export const pausable = computed(() => {
  const a = algorithm.value;
  return !!a && isPausable(a, paramsInForce(a));
});

export interface PausedTraining {
  checkpoint: TrainingCheckpoint;
  label: string;
  datasetName: string;
  savedAt: string;
}

/** The paused training (kept on the device when the session is). */
export const paused = signal<PausedTraining | null>(null);
/** Last checkpoint of the running fit. */
export const latestCheckpoint = signal<TrainingCheckpoint | null>(null);
/** Pause asked: the fit stops at its next checkpoint (no work lost). */
export const pausePending = signal(false);
/** Save a checkpoint file every N epochs while training (0 = off). */
export const checkpointEveryEpochs = signal(0);

/** What a checkpoint belongs to: algorithm, settings, data, roles and validation. */
function savePaused(p: PausedTraining | null): void {
  paused.value = p;
}

export function discardPaused(): void {
  savePaused(null);
  if (fitState.value?.status === "paused") fitState.value = null;
}

export function downloadCheckpoint(cp: TrainingCheckpoint): void {
  downloadBlob(checkpointFileName(cp), serializeCheckpoint(cp), "application/json");
}

/** Pause the running fit at its next checkpoint. */
export function requestPause(): void {
  if (fitState.value?.status === "running" && fitState.value.pausable) pausePending.value = true;
}

export async function resumePaused(): Promise<void> {
  const p = paused.value;
  if (!p) throw new Error("No paused training.");
  await fit({ resume: p.checkpoint });
}

/** Continue a training from a checkpoint file (the settings and data must be the same as when it was saved). */
export async function resumeFromFile(file: Blob): Promise<void> {
  const cp = parseCheckpoint(new TextDecoder().decode(await readBytes(file)));
  if (!cp.key) throw new Error("This checkpoint does not say which training it belongs to.");
  await fit({ resume: cp });
}

export async function fit(opts: { resume?: TrainingCheckpoint } = {}): Promise<void> {
  if (blockers.value.length) throw new Error(blockers.value.map((b) => b.text).join(" "));
  const d = trainData.value!;
  // Once trained on, the page keeps this dataset (a dataset added later does not replace it).
  trainDatasetId.value ??= d.entry.id;
  const { input, config, evalLabel, dataset } = await buildExperiment();
  const key = trainingKey(input, config);
  if (opts.resume && opts.resume.key !== key) {
    throw new Error("This checkpoint belongs to another training: the algorithm, its settings, the data, the target, the features or the validation changed since it was saved.");
  }
  // The model's settings used become its starting values next time (remembered values).
  if (!opts.resume) {
    const algo = getAlgorithm(config.algorithmId);
    recordUse(modelDefaultKey(algo.id), normalizeValues(paramsInForce(algo), algo.params));
  }
  // The untrained model goes to the session at the start [D13], unless identical to the last Save Model.
  let configSkippedSameAs: string | null = null;
  const cfg = modelConfigFile();
  if (cfg && !opts.resume) {
    try {
      const sv = await saveAuto(MODEL_KEY, modelRecord(cfg));
      configSkippedSameAs = sv.skippedSameAs;
      if (sv.record) savedIds.model = sv.record.id;
    } catch {
      /* The session registry is a convenience: training goes on */
    }
  }
  // The training configuration too (§2.2), and it becomes the default for this algorithm.
  const tcfg = trainingConfigFile();
  if (tcfg && !opts.resume) {
    recordUse(trainingDefaultKey(config.algorithmId), trainingDefaultValues());
    try {
      const sv = await saveAuto(CONFIG_KEY, trainingConfigRecord(tcfg));
      if (sv.record) savedIds.config = sv.record.id;
    } catch {
      /* The session registry is a convenience: training goes on */
    }
  }
  const startedAt = Date.now();
  const canPause = pausable.value;
  const label = `${getAlgorithm(config.algorithmId).label} on ${d.entry.name}`;
  const base: FitState = { status: "running", pausable: canPause, job: null, progress: null, loss: null, result: null, error: null, datasetName: d.entry.name, dataset: null, startedAt, evalLabel: {}, configSkippedSameAs, preprocessing: preprocessingOf(d.entry, d.entry.activeVersion) };
  fitState.value = base;
  latestCheckpoint.value = null;
  pausePending.value = false;
  const set = (patch: Partial<FitState>) => (fitState.value = { ...fitState.value!, ...patch });
  let pausedNow = false;
  let job: Job<ExperimentResult> | null = null;
  const every = canPause ? checkpointEveryEpochs.value : 0;
  const onCheckpoint = (raw: TrainingCheckpoint) => {
    const cp: TrainingCheckpoint = { ...raw, key, label, createdAt: new Date().toISOString() };
    latestCheckpoint.value = cp;
    // A checkpoint file at every multiple of `every` epochs (the fit stops there too).
    if (every > 0 && cp.partial && cp.partial.state.epoch % every === 0 && cp.partial.state.epoch < cp.partial.state.epochs) downloadCheckpoint(cp);
    if (pausePending.value && cp.partial && job) {
      pausePending.value = false;
      pausedNow = true;
      savePaused({ checkpoint: cp, label, datasetName: d.entry.name, savedAt: cp.createdAt! });
      void recordTraining(null, dataset, d.entry.name, evalLabel, { checkpoint: cp, loss: fitState.value?.loss ?? null });
      job.cancel("paused");
    }
  };
  try {
    lastExperiment = { input, config };
    set({ evalLabel, dataset });
    let result: ExperimentResult | null = null;
    if (typeof Worker !== "undefined") {
      try {
        job = submit<ExperimentResult>("experiment.run", { input, config, ...(canPause ? { checkpoints: true, checkpointEvery: every } : {}), ...(opts.resume ? { resume: opts.resume } : {}) }, { label: `Train ${getAlgorithm(config.algorithmId).label}`, origin: "/train" });
        set({ job });
        const stop = job.progress.subscribe((p) => {
          if (!p) return;
          if (p.checkpoint) return onCheckpoint(p.checkpoint as TrainingCheckpoint);
          set({ progress: { stage: p.stage ?? "", done: p.done ?? 0, total: p.total ?? 0, ...(p.label ? { label: p.label } : {}) }, ...(p.loss ? { loss: p.loss } : {}) });
        });
        try {
          result = await job.result;
        } finally {
          stop();
        }
      } catch (err) {
        if (!(err instanceof EngineUnavailableError)) throw err;
      }
    }
    if (!result) {
      const ex = wasmExports();
      if (!ex) throw new Error("The computation engine is not running.");
      const resume = canPause || opts.resume ? createResumeSession(opts.resume ?? null, onCheckpoint, every) : null;
      result = await runExperiment(ex, input, config, { onProgress: (p) => set({ progress: p, ...(p.loss ? { loss: p.loss } : {}) }), ...(resume ? { resume } : {}) });
    }
    set({ status: "done", result, job: null });
    void recordTraining(result, dataset, d.entry.name, evalLabel);
    if (opts.resume && paused.value?.checkpoint.key === key) savePaused(null);
    recordTrained(result, d.entry.name, fitState.value?.dataset ?? null, lastExperiment, fitState.value?.preprocessing?.fitted ?? null);
  } catch (err) {
    const name = (err as Error).name;
    const cancelled = name === "JobCancelledError" || name === "ExperimentCancelledError";
    set({ status: pausedNow ? "paused" : cancelled ? "cancelled" : "failed", error: cancelled ? null : (err as Error).message, job: null });
  } finally {
    pausePending.value = false;
  }
}

export function cancelFit(): void {
  pausePending.value = false;
  fitState.value?.job?.cancel();
}

export function resolvedTaskLabel(t: ResolvedTask): string {
  return { regression: "regression", binary: "binary classification", multiclass: "multiclass classification", clustering: "clustering", anomaly: "anomaly detection", decomposition: "decomposition" }[t];
}

// ── Advanced: hyperparameter search (MVP D9, UI plan U10.4) ───────────────


export type { SpaceEntry };

/** Search space per algorithm: each searchable parameter with its suggested range, off by default. */
export const searchSpaces = signal<Record<string, Record<string, SpaceEntry>>>({});
export const searchStrategy = signal<"grid" | "random">("grid");
export const searchIterations = signal(10);
export const searchMetric = signal<string>("auto");

export function spaceFor(a: AlgorithmSpec): Record<string, SpaceEntry> {
  return spaceForCore(a, searchSpaces.value[a.id] ?? {});
}

export function setSpaceEntry(a: AlgorithmSpec, name: string, e: SpaceEntry): void {
  searchSpaces.value = { ...searchSpaces.value, [a.id]: { ...spaceFor(a), [name]: e } };
}

export function activeSpace(a: AlgorithmSpec): SearchSpace {
  return activeSpaceOf(spaceFor(a));
}

/** Folds of one candidate's evaluation (the Data section's protocol). */
export function foldsPerCandidate(): number {
  return foldsPerCandidateOf(validationMode.value === "dataset" ? null : protocol.value, trainData.value?.dataset.rowIds.length ?? 1);
}

/** Candidates and model fits the search will run (or the reason it cannot). */
export const searchEstimate = computed<{ candidates: number; fits: number; error: string | null }>(() => {
  const a = algorithm.value;
  if (!a) return { candidates: 0, fits: 0, error: "Choose an algorithm." };
  const space = activeSpace(a);
  if (!Object.keys(space).length) return { candidates: 0, fits: 0, error: "Tick at least one setting to search." };
  try {
    validateSearchSpace(a, space);
    const n = searchStrategy.value === "grid" ? gridCandidates(space).length : Math.max(1, Math.floor(searchIterations.value));
    return { candidates: n, fits: n * foldsPerCandidate() + 1, error: null };
  } catch (err) {
    return { candidates: 0, fits: 0, error: (err as Error).message };
  }
});

export interface SearchState {
  status: "running" | "done" | "failed" | "cancelled";
  job: Job<SearchOutcome> | null;
  progress: { done: number; total: number } | null;
  outcome: SearchOutcome | null;
  error: string | null;
}

export const searchState = signal<SearchState | null>(null);

export async function runTrainSearch(): Promise<void> {
  if (blockers.value.length) throw new Error(blockers.value.map((b) => b.text).join(" "));
  if (trainData.value) trainDatasetId.value ??= trainData.value.entry.id;
  const est = searchEstimate.value;
  if (est.error) throw new Error(est.error);
  const a = algorithm.value!;
  searchState.value = { status: "running", job: null, progress: null, outcome: null, error: null };
  const set = (patch: Partial<SearchState>) => (searchState.value = { ...searchState.value!, ...patch });
  try {
    const { input, config, evalLabel, dataset } = await buildExperiment();
    const sconfig: SearchConfig = { ...config, search: { strategy: searchStrategy.value, space: activeSpace(a), nIter: searchIterations.value, seed: seedOfSettings(), ...(searchMetric.value !== "auto" ? { metric: searchMetric.value } : {}), refitBest: true } };
    let outcome: SearchOutcome | null = null;
    if (typeof Worker !== "undefined") {
      try {
        const job = submit<SearchOutcome>("experiment.search", { input, config: sconfig }, { label: `Search ${a.label}`, origin: "/train" });
        set({ job });
        const stop = job.progress.subscribe((p) => p && p.stage !== "model" && set({ progress: { done: p.done ?? 0, total: p.total ?? 0 } }));
        try {
          outcome = await job.result;
        } finally {
          stop();
        }
      } catch (err) {
        if (!(err instanceof EngineUnavailableError)) throw err;
      }
    }
    if (!outcome) {
      const ex = wasmExports();
      if (!ex) throw new Error("The computation engine is not running.");
      outcome = await runSearch(ex, input, sconfig, { onProgress: (p) => p.stage !== "model" && set({ progress: { done: p.done, total: p.total } }) });
    }
    set({ status: "done", outcome, job: null });
    // The best candidate, refitted with the full protocol, becomes the shown result.
    const td = trainData.value;
    const prep = td ? preprocessingOf(td.entry, td.entry.activeVersion) : { fitted: null, unknown: null };
    if (outcome.best) recordTrained(outcome.best, td?.entry.name ?? "", dataset, { input, config: { ...config, params: { ...(config.params ?? {}), ...(outcome.preset?.params ?? {}) } } }, prep.fitted);
    if (outcome.best) fitState.value = { status: "done", job: null, progress: null, loss: null, result: outcome.best, error: null, datasetName: td?.entry.name ?? "", dataset, startedAt: Date.now(), evalLabel, preprocessing: prep };
  } catch (err) {
    const name = (err as Error).name;
    const cancelled = name === "JobCancelledError" || name === "ExperimentCancelledError";
    set({ status: cancelled ? "cancelled" : "failed", error: cancelled ? null : (err as Error).message, job: null });
  }
}

export function cancelSearch(): void {
  searchState.value?.job?.cancel();
}

/** "Use best configuration": the best candidate's parameters become the algorithm's settings. */
export function useBestConfiguration(): boolean {
  const o = searchState.value?.outcome;
  if (!o?.preset) return false;
  algorithmId.value = o.preset.algorithmId;
  setParams(o.preset.algorithmId, { ...o.preset.params } as ParamValues);
  return true;
}

// ── Work in progress (Plan MVP Improvement §2.5) ────────────────────────────
interface TrainSnapshot {
  algorithmId: string | null;
  paramsByAlgorithm: Record<string, ParamValues>;
  /** Earlier versions: ignored (Show all models is the answer left empty). */
  showAllAlgorithms?: boolean;
  targetChoice: string | null | undefined;
  taskChoice: AutomationValue<"regression" | "classification">;
  featureSelector: ColumnSelector;
  trainDatasetId: string | null;
  validationMode: ValidationMode;
  validationDatasetId: string | null;
  protocol: EvaluationProtocol;
  checkpointEveryEpochs: number;
  searchSpaces: Record<string, Record<string, SpaceEntry>>;
  searchStrategy: "grid" | "random";
  searchIterations: number;
  searchMetric: string;
  predictAnswer?: PredictAnswer | null;
  trainSeed?: string;
  /** A paused training: its checkpoint resumes exactly where it stopped. */
  paused: PausedTraining | null;
}
