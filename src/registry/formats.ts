/**
 * Artifact formats (MVP plan 2.1). Every file SpinoML writes for reuse is JSON with a `format`
 * field (and a version), which gives the type check on import [D17] and lets old files migrate.
 *
 * | Element type | Single-element file(s)                                   | format                       |
 * |--------------|----------------------------------------------------------|------------------------------|
 * | script       | pipeline + download block                                | spinoml-script               |
 * | model        | untrained configuration                                  | spinoml-model-config         |
 * | training     | three files: weights, outputs, metrics report            | spinoml-model, spinoml-model-outputs, spinoml-metrics-report |
 * | prediction   | models used + outputs + metrics and comparison           | spinoml-prediction-run       |
 * | plot         | chart document                                           | spinoml-chart                |
 *
 * Collection files ("Download all …") start with `spinomlHistoryCollection`; single files never
 * have that key, so import tests for it first.
 */
import type { SpinomlModelFile } from "../models/bundle";

/**
 * Element types (Plan MVP Improvement §2.1). The five original types keep their ids and meaning:
 * `training` is a training result (weights, outputs, metrics), `prediction` a prediction run.
 * The others are parts of main elements. Records of every type share one store; main elements (the
 * end result of a category) reference their parts by record id (`SessionRecord.refs`).
 */
export type ElementType =
  | "script"
  | "model"
  | "training"
  | "prediction"
  | "plot"
  | "dataset"
  | "fixScript"
  | "scriptRun"
  | "trainingConfig"
  | "trainingRun"
  | "predictionConfig"
  | "predictionOutputs"
  | "performanceReport"
  | "visualization";
/** The main types of single-element files. */
export const LISTED_TYPES: readonly ElementType[] = ["script", "model", "training", "prediction", "plot"];

export type ElementCategory = "data" | "train" | "predict" | "visualize";
export const ELEMENT_CATEGORIES: readonly ElementCategory[] = ["data", "train", "predict", "visualize"];

/** Every type, by category: the main element first, then the parts (display order). */
export const TYPES_OF_CATEGORY: Record<ElementCategory, readonly ElementType[]> = {
  data: ["scriptRun", "dataset", "script", "fixScript"],
  train: ["trainingRun", "model", "trainingConfig", "training"],
  predict: ["prediction", "predictionConfig", "predictionOutputs", "performanceReport"],
  visualize: ["visualization", "plot"],
};
export const ELEMENT_TYPES: readonly ElementType[] = ELEMENT_CATEGORIES.flatMap((c) => TYPES_OF_CATEGORY[c]);
export const CATEGORY_OF_TYPE = Object.fromEntries(ELEMENT_CATEGORIES.flatMap((c) => TYPES_OF_CATEGORY[c].map((t) => [t, c]))) as Record<ElementType, ElementCategory>;
/** The main element of each category: saved when the category's end action completes. */
export const MAIN_TYPE: Record<ElementCategory, ElementType> = { data: "scriptRun", train: "trainingRun", predict: "prediction", visualize: "visualization" };
export const isMainType = (t: ElementType): boolean => MAIN_TYPE[CATEGORY_OF_TYPE[t]] === t;

export const ARTIFACT_FORMAT_VERSION = "1.0.0";

export type ArtifactFormat =
  | "spinoml-script"
  | "spinoml-model-config"
  | "spinoml-model"
  | "spinoml-model-outputs"
  | "spinoml-metrics-report"
  | "spinoml-training"
  | "spinoml-training-checkpoint"
  | "spinoml-prediction-run"
  | "spinoml-chart"
  | "spinoml-fix-script"
  | "spinoml-training-config"
  | "spinoml-prediction-config";

/** Which element type each format belongs to. */
export const TYPE_OF_FORMAT: Record<ArtifactFormat, ElementType> = {
  "spinoml-script": "script",
  "spinoml-model-config": "model",
  "spinoml-model": "training",
  "spinoml-model-outputs": "training",
  "spinoml-metrics-report": "training",
  "spinoml-training": "training",
  "spinoml-training-checkpoint": "training",
  "spinoml-prediction-run": "prediction",
  "spinoml-chart": "plot",
  "spinoml-fix-script": "fixScript",
  "spinoml-training-config": "trainingConfig",
  "spinoml-prediction-config": "predictionConfig",
};

/** A prediction configuration (Plan MVP Improvement M7): the data, the models by name with their thresholds, the seed. */
export interface PredictionConfigFile {
  format: "spinoml-prediction-config";
  formatVersion: string;
  datasetName: string | null;
  models: Array<{ label: string; threshold: number | null }>;
  seed: string;
  createdAt?: string;
}

/** A training configuration (Plan MVP Improvement §0): what the training does with a model, not the model. */
export interface TrainingConfigFile {
  format: "spinoml-training-config";
  formatVersion: string;
  /** The model it was made with (informative: any model can train with it). */
  model: { algorithmId: string; algorithmLabel: string } | null;
  datasetName: string;
  target: string | null;
  task: "auto" | "regression" | "classification";
  answer?: string;
  features: string[];
  validation: { mode: "split" | "dataset"; datasetName?: string | null };
  protocol: Record<string, unknown>;
  seed: string;
  checkpointEveryEpochs?: number;
  search: { strategy: "grid" | "random"; iterations: number; metric: string; spaces: Record<string, unknown> };
  createdAt?: string;
}

/** A Fix script (Plan MVP Improvement §2.8): steps on the raw table of one dataset. */
export interface FixScriptFile {
  format: "spinoml-fix-script";
  formatVersion: string;
  name: string;
  /** The dataset it was written for (a name: the script can be replayed on a new copy of the file). */
  datasetName: string | null;
  steps: import("../preprocessing/fix/steps").FixStep[];
  createdAt?: string;
}

export const TYPE_LABEL: Record<ElementType, string> = {
  script: "preprocessing script",
  model: "model configuration",
  training: "training",
  prediction: "prediction run",
  plot: "plot",
  dataset: "dataset",
  fixScript: "Fix script",
  scriptRun: "script run",
  trainingConfig: "training configuration",
  trainingRun: "training (dataset, model, configuration and results)",
  predictionConfig: "prediction configuration",
  predictionOutputs: "prediction outputs",
  performanceReport: "performance report",
  visualization: "plot with its data",
};

/** Untrained model: what Train needs to train it again. Columns by NAME (portable). */
export interface ModelConfigFile {
  format: "spinoml-model-config";
  formatVersion: string;
  algorithmId: string;
  algorithmVersion: number;
  algorithmLabel: string;
  params: Record<string, unknown>;
  task: "auto" | "regression" | "classification";
  target: string | null;
  features: string[];
  protocol: Record<string, unknown>;
  validation: { mode: "split" | "dataset"; datasetName?: string | null };
  /** "What do you want to predict?" (number, category, yesno, none) when answered. */
  answer?: string;
  createdAt: string;
}

/** One evaluated set: exactly what the model charts read (charts/specs/model.ts EvalView). */
export interface OutputsSet {
  name: string;
  rowIds: string[];
  yTrue: number[];
  predictions: number[];
  proba?: number[];
  decision?: number[];
}

export interface ModelOutputsFile {
  format: "spinoml-model-outputs";
  formatVersion: string;
  algorithmId: string;
  task: string;
  targetName: string | null;
  labels: string[] | null;
  labelType: string | null;
  datasetFingerprint: string;
  sets: OutputsSet[];
}

export interface MetricsReportFile {
  format: "spinoml-metrics-report";
  formatVersion: string;
  algorithmId: string;
  task: string;
  protocol: unknown;
  datasetFingerprint: string;
  evalSetNames: Record<string, string>;
  summary: unknown;
  baselineSummary: unknown;
  splits: unknown[];
  warnings: string[];
  /** Paused training: the metrics so far. */
  status?: { state: "finished" } | { state: "paused"; epoch: number; epochs: number };
}

/** A training inside a collection file (single downloads are the three files). */
export interface TrainingFile {
  format: "spinoml-training";
  formatVersion: string;
  model: (SpinomlModelFile & { format?: "spinoml-model" }) | null;
  outputs: ModelOutputsFile | null;
  metrics: MetricsReportFile | null;
  status: { state: "finished" } | { state: "paused"; epoch: number; epochs: number };
  /** Paused trainings: the checkpoint to resume from (engine format). */
  checkpoint?: unknown;
}

export interface PredictionRunFile {
  format: "spinoml-prediction-run";
  formatVersion: string;
  createdAt: string;
  dataset: { name: string; fingerprint: string };
  models: Array<SpinomlModelFile & { format?: "spinoml-model" }>;
  outputs: Array<{ model: string; output: ModelOutputsFile | null }>;
  metrics: Array<{ model: string; metrics: Record<string, number | null> | null }>;
  comparison: unknown;
}

export interface CollectionFile {
  spinomlHistoryCollection: { formatVersion: string; type: ElementType; exportedAt: string; count: number };
  items: unknown[];
}

/** The `format` of a parsed JSON value (the model file's older `kind` field counts). */
export function formatOf(v: unknown): ArtifactFormat | null {
  if (!v || typeof v !== "object" || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  const f = typeof o.format === "string" ? o.format : typeof o.kind === "string" ? o.kind : null;
  return f && f in TYPE_OF_FORMAT ? (f as ArtifactFormat) : null;
}

export function isCollection(v: unknown): v is CollectionFile {
  return !!v && typeof v === "object" && !Array.isArray(v) && Object.keys(v as object)[0] === "spinomlHistoryCollection";
}

export class ArtifactTypeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ArtifactTypeError";
  }
}

/** What a JSON text holds, checked against the types this place accepts [D17]. */
export function readArtifact(text: string, accepted: readonly ElementType[]): { collection: boolean; type: ElementType; items: Array<{ format: ArtifactFormat; value: unknown }> } {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    throw new ArtifactTypeError("This file is not JSON: it was not written by SpinoML.");
  }
  const want = accepted.map((t) => TYPE_LABEL[t]).join(" or ");
  if (isCollection(v)) {
    const head = v.spinomlHistoryCollection;
    if (!accepted.includes(head.type)) throw new ArtifactTypeError(`This file holds ${head.count} ${TYPE_LABEL[head.type]}(s), not a ${want}.`);
    const items = (Array.isArray(v.items) ? v.items : []).map((it) => ({ format: formatOf(it), value: it }));
    const bad = items.filter((i) => !i.format || TYPE_OF_FORMAT[i.format] !== head.type);
    if (bad.length) throw new ArtifactTypeError(`${bad.length} item(s) of this collection are not ${TYPE_LABEL[head.type]}s.`);
    return { collection: true, type: head.type, items: items as Array<{ format: ArtifactFormat; value: unknown }> };
  }
  const f = formatOf(v);
  if (!f) throw new ArtifactTypeError("This JSON file was not written by SpinoML (no known format field).");
  const type = TYPE_OF_FORMAT[f];
  if (!accepted.includes(type)) throw new ArtifactTypeError(`This file is a ${TYPE_LABEL[type]}, not a ${want}.`);
  return { collection: false, type, items: [{ format: f, value: v }] };
}

/** A collection file of one type. */
export function collectionText(type: ElementType, items: unknown[]): string {
  const file: CollectionFile = { spinomlHistoryCollection: { formatVersion: ARTIFACT_FORMAT_VERSION, type, exportedAt: new Date().toISOString(), count: items.length }, items };
  return JSON.stringify(file, (_k, x) => (typeof x === "bigint" ? x.toString() : x), 2);
}

/** A model file as plain JSON [D11]: the v2 content with `format: "spinoml-model"` first. */
export function modelJsonText(file: SpinomlModelFile): string {
  const { kind: _k, ...rest } = file;
  return `${JSON.stringify({ format: "spinoml-model", kind: "spinoml-model", ...rest }, null, 2)}\n`;
}
