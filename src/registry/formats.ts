/**
 * The files of SpinoML. Every file written for reuse is JSON with a `format` field (and a version),
 * which gives the type check when it is read.
 *
 * | Type           | Holds                                            | format                       |
 * |----------------|--------------------------------------------------|------------------------------|
 * | script         | the steps and the output of a script             | spinoml-script               |
 * | fixScript      | the steps that repaired a file                   | spinoml-fix-script           |
 * | model          | an algorithm and its settings, not trained       | spinoml-model-config         |
 * | trainingConfig | what a training did with a model                 | spinoml-training-config      |
 * | training       | the trained model, its outputs, its metrics, or a paused training | spinoml-model, spinoml-model-outputs, spinoml-metrics-report, spinoml-training-checkpoint |
 * | prediction     | the models used, their outputs, their comparison | spinoml-prediction-run       |
 * | plot           | a chart                                          | spinoml-chart                |
 */
import type { SpinomlModelFile } from "../models/bundle";

/** What a file holds. */
export type ElementType = "script" | "model" | "training" | "prediction" | "plot" | "fixScript" | "trainingConfig";

export const ARTIFACT_FORMAT_VERSION = "1.0.0";

export type ArtifactFormat =
  | "spinoml-script"
  | "spinoml-model-config"
  | "spinoml-model"
  | "spinoml-model-outputs"
  | "spinoml-metrics-report"
  | "spinoml-training-checkpoint"
  | "spinoml-prediction-run"
  | "spinoml-chart"
  | "spinoml-fix-script"
  | "spinoml-training-config";

/** What a file of each format holds. */
export const TYPE_OF_FORMAT: Record<ArtifactFormat, ElementType> = {
  "spinoml-script": "script",
  "spinoml-model-config": "model",
  "spinoml-model": "training",
  "spinoml-model-outputs": "training",
  "spinoml-metrics-report": "training",
  "spinoml-training-checkpoint": "training",
  "spinoml-prediction-run": "prediction",
  "spinoml-chart": "plot",
  "spinoml-fix-script": "fixScript",
  "spinoml-training-config": "trainingConfig",
};

/** A training configuration: what the training does with a model, not the model. */
export interface TrainingConfigFile {
  format: "spinoml-training-config";
  formatVersion: string;
  /** The model it was made with, and its settings (for information: any model can train with it). */
  model: { algorithmId: string; algorithmLabel: string; params: Record<string, unknown> };
  datasetName: string;
  target: string | null;
  task: "auto" | "regression" | "classification";
  features: string[];
  validation: { mode: "split" } | { mode: "dataset"; datasetName: string };
  /** Columns by name. */
  protocol: Record<string, unknown>;
  /** The columns that weigh, group, order or stratify the rows, by name. */
  roles: Record<string, string>;
  /** The preprocessing script of the training. */
  script?: Record<string, unknown>;
  seed: string;
  createdAt: string;
}

/** A Fix script: steps on the raw table of one dataset. */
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
  fixScript: "Fix script",
  trainingConfig: "training configuration",
};

/** An algorithm and its settings, not trained. Columns by NAME, so that it serves on another dataset. */
export interface ModelConfigFile {
  format: "spinoml-model-config";
  formatVersion: string;
  algorithmId: string;
  algorithmVersion: number;
  algorithmLabel: string;
  params: Record<string, unknown>;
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

export interface PredictionRunFile {
  format: "spinoml-prediction-run";
  formatVersion: string;
  createdAt: string;
  dataset: { name: string; fingerprint: string };
  models: SpinomlModelFile[];
  outputs: Array<{ model: string; output: ModelOutputsFile | null }>;
  metrics: Array<{ model: string; metrics: Record<string, number | null> | null }>;
  comparison: unknown;
}

/** The `format` of a parsed JSON value. */
export function formatOf(v: unknown): ArtifactFormat | null {
  if (!v || typeof v !== "object" || Array.isArray(v)) return null;
  const f = (v as Record<string, unknown>).format;
  return typeof f === "string" && Object.hasOwn(TYPE_OF_FORMAT, f) ? (f as ArtifactFormat) : null;
}

export class ArtifactTypeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ArtifactTypeError";
  }
}

/** What a JSON text holds, checked against the types this place accepts. */
export function readArtifact(text: string, accepted: readonly ElementType[]): { type: ElementType; items: Array<{ format: ArtifactFormat; value: unknown }> } {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    throw new ArtifactTypeError("This file is not JSON: it was not written by SpinoML.");
  }
  const want = accepted.map((t) => TYPE_LABEL[t]).join(" or ");
  const f = formatOf(v);
  if (!f) throw new ArtifactTypeError("This JSON file was not written by SpinoML (no known format field).");
  const type = TYPE_OF_FORMAT[f];
  if (!accepted.includes(type)) throw new ArtifactTypeError(`This file is a ${TYPE_LABEL[type]}, not a ${want}.`);
  return { type, items: [{ format: f, value: v }] };
}

/** The text of a model file: one value per line, except for a large model (a forest), which takes half the space without that. */
export function modelJsonText(file: SpinomlModelFile): string {
  const text = JSON.stringify(file);
  return `${text.length > 1_000_000 ? text : JSON.stringify(file, null, 2)}\n`;
}
