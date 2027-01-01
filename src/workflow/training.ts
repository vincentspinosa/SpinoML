/**
 * Building a training: the columns that can be a target and the task they give, the roles of the experiment,
 * the validation dataset joined with the training one, the preprocessing kept with a model, what can pause,
 * checkpoint keys and names.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import { cellText } from "../dataset/datetime-text";
import type { AlgorithmSpec } from "../models/registry";
import type { ParamValues } from "../core/params";
import type { Role, RoleMap } from "../dataset/roles";
import type { FittedPipeline } from "../pipeline/fitted";
import type { VersionPrep } from "../pipeline/lineage";
import type { EvaluationProtocol, ExperimentConfig, ExperimentInput } from "../evaluation/protocol";
import { resolveSelector, type ColumnSelector } from "../pipeline/selector";
import { schemaOf } from "../pipeline/schema";
import { alike, conform, meaningOf, trainedColumn } from "../pipeline/conform";
import { emptyColumnLike } from "../preprocessing/ops/helpers";
import { createDataset } from "../dataset/canonical";
import { hashNumbers, type TrainingCheckpoint } from "../engine/mlp-checkpoint";
import { safeNamePart } from "./names";

function distinctCount(c: ColumnData, cap: number): number {
  const seen = new Set<string>();
  for (let i = 0; i < c.values.length && seen.size <= cap; i++) if (c.valid[i]) seen.add(cellText(c.values[i]!));
  return seen.size;
}

// ── What is predicted ───────────────────────────────────────────────────

export type PredictAnswer = "number" | "category" | "yesno" | "none";
export const ANSWERS: readonly PredictAnswer[] = ["number", "category", "yesno", "none"];
export function answerTask(a: PredictAnswer): "regression" | "classification" | "unsupervised" {
  return a === "number" ? "regression" : a === "none" ? "unsupervised" : "classification";
}

/** Columns that can be the target for an answer: numbers; a few distinct values; exactly two values. */
export function fittingTargets(ds: CanonicalDataset, a: PredictAnswer | null): ColumnData[] {
  if (a === null) return ds.columns;
  if (a === "none") return [];
  return ds.columns.filter((c) => {
    if (a === "number") return c.meta.storedType === "Float" || c.meta.storedType === "Integer";
    const k = distinctCount(c, 21);
    return a === "yesno" ? k === 2 : k >= 2 && k <= 20;
  });
}

export function algorithmFits(a: AlgorithmSpec, t: "regression" | "classification" | "unsupervised" | null): boolean {
  if (t === null) return true;
  if (t === "unsupervised") return !a.needsTarget;
  if (!a.needsTarget) return false;
  return a.family === t || !!a.resolveTask;
}

// ── Roles for the experiment ─────────────────────────────────────────────

/** The roles of the dataset with the chosen target and the chosen features (others excluded). */
export function experimentRolesCore(dataset: CanonicalDataset, roles: RoleMap, target: string | null, selector: ColumnSelector): RoleMap {
  const base: Record<string, Role> = {};
  for (const c of dataset.columns) {
    const r = roles[c.meta.id] ?? "feature";
    base[c.meta.id] = r === "target" ? "exclude" : r;
  }
  if (target) base[target] = "target";
  const sel = resolveSelector(selector, schemaOf(dataset, false), base);
  const chosen = new Set(sel.columns.map((c) => c.id));
  for (const c of dataset.columns) {
    const id = c.meta.id;
    if (id === target) continue;
    if (chosen.has(id)) base[id] = "feature";
    else if (base[id] === "feature") base[id] = "exclude";
  }
  return base;
}

/** Selected features the models cannot take as they are (text, categories, dates). */
export function nonNumericColumns(dataset: CanonicalDataset, featureIds: readonly string[]): ColumnData[] {
  const ids = new Set(featureIds);
  return dataset.columns.filter((c) => ids.has(c.meta.id) && !["Integer", "Float", "Boolean"].includes(c.meta.storedType));
}

// ── Validation dataset ──────────────────────────────────────────────

/** Training and validation datasets as one dataset (row ids kept apart) with the predefined split. */
export async function joinForValidation(train: CanonicalDataset, val: CanonicalDataset, optional: (columnId: string) => boolean = () => false): Promise<{ dataset: CanonicalDataset; trainIds: string[]; valIds: string[]; warnings: string[] }> {
  const trained = train.columns.map(trainedColumn);
  const other = await conform(val, trained);
  const meaning = meaningOf(trained, other, () => true, "in the training data", "in the validation data");
  if (meaning.errors.length) throw new Error(meaning.errors.join(" "));
  const columns: ColumnData[] = [];
  const missing: string[] = [];
  for (const c of train.columns) {
    const v = other.columns.find((x) => x.meta.name === c.meta.name) ?? (optional(c.meta.id) ? emptyColumnLike(c.meta, val.rowIds.length) : null);
    if (!v) {
      missing.push(c.meta.name);
      continue;
    }
    const [a, b] = [c.meta.storedType, v.meta.storedType];
    if (!alike(a, b) || (a !== b && (a === "Boolean" || b === "Boolean"))) throw new Error(`“${c.meta.name}” is ${a} in the training dataset and ${b} in the validation dataset.`);
    // Whole numbers in one file, decimal numbers in the other: decimal numbers. Texts: the type of the training.
    const storedType = a === b || !["Integer", "Float"].includes(a) ? a : "Float";
    const values = [...(c.values as unknown[]), ...(v.values as unknown[])].map((x) => (storedType === "Float" ? Number(x) : x)) as ColumnData["values"];
    const valid = [...c.valid, ...v.valid];
    const { categories: _c, ...meta } = c.meta;
    const categories = storedType === "Categorical" ? [...new Set([...(c.meta.categories ?? []), ...(v.meta.categories ?? []), ...(values as string[]).filter((_, i) => valid[i])])] : undefined;
    columns.push({ meta: { ...meta, storedType, ...(categories ? { categories } : {}) }, valid, values });
  }
  if (missing.length) throw new Error(`The validation dataset has no column ${missing.map((m) => `“${m}”`).join(", ")}.`);
  const trainIds = train.rowIds.map((r) => `train:${r}`);
  const valIds = val.rowIds.map((r) => `validation:${r}`);
  const dataset = await createDataset({ id: `${train.id}+${val.id}`, columns, rowCount: trainIds.length + valIds.length, rowIds: [...trainIds, ...valIds] });
  return { dataset, trainIds, valIds, warnings: meaning.warnings };
}

// ── Preprocessing kept with the model ───────────────────────────────────

export interface TrainingPreprocessing {
  /** The fitted preprocessing that made the training dataset: kept in the model file. */
  fitted: FittedPipeline | null;
  /** The dataset was preprocessed, but its preprocessing cannot be kept (why). */
  unknown: string | null;
  /** Then: the run whose steps learned values. */
  run?: string;
}

/** How the training dataset was made from the data as imported (the model file keeps it, for new raw data). */
export function preprocessingOf(p: VersionPrep | undefined): TrainingPreprocessing {
  if (p?.kind === "unknown") return { fitted: null, unknown: p.reason, ...(p.learned ? { run: p.learned.run } : {}) };
  return { fitted: p?.fitted ?? null, unknown: null };
}

// ── Pause / resume (MLP), checkpoints ──────────────────────────────────

/** The MLP trained in epochs can pause (not full-batch L-BFGS, not a single epoch). */
export function isPausable(a: AlgorithmSpec, params: ParamValues): boolean {
  if (a.id !== "mlp") return false;
  return params.optimizer !== "lbfgs" && (params.epochs === undefined || Number(params.epochs) > 1);
}

/** What a training is (data, roles, configuration): a checkpoint resumes only the same training. */
export function trainingKey(input: ExperimentInput, config: ExperimentConfig): string {
  const text = JSON.stringify({ data: input.dataset.fingerprint, roles: input.roles, config }, (_k, v: unknown) => (typeof v === "bigint" ? v.toString() : v));
  return hashNumbers(Array.from(text, (ch) => ch.charCodeAt(0)));
}

export function checkpointFileName(cp: TrainingCheckpoint): string {
  const at = cp.partial ? `_fit${cp.partial.index + 1}_epoch${cp.partial.state.epoch}` : "";
  return `${safeNamePart(cp.label ?? "training") || "training"}${at}_checkpoint.json`;
}


// ── The experiment ───────────────────────────────────────────────────────

/** Training data, roles and choices → the experiment (a separate validation dataset: predefined split). */
export async function buildExperimentCore(c: {
  dataset: CanonicalDataset;
  roles: RoleMap;
  algorithmId: string;
  params: ParamValues;
  task: "regression" | "classification" | "unsupervised" | null;
  protocol: EvaluationProtocol;
  seed: string;
  /** A separate validation dataset (null: split the training data). */
  validation: CanonicalDataset | null;
  /** The columns that the validation dataset may lack: neither the model nor the script reads them there. */
  optional?: (columnId: string) => boolean;
}): Promise<{ input: ExperimentInput; config: ExperimentConfig; evalLabel: Record<string, string>; dataset: CanonicalDataset; warnings: string[] }> {
  const taskCfg: ExperimentConfig["task"] = c.task === "regression" || c.task === "classification" ? c.task : "auto";
  if (c.validation) {
    const j = await joinForValidation(c.dataset, c.validation, c.optional);
    const vroles: Record<string, Role> = {};
    for (const col of j.dataset.columns) vroles[col.meta.id] = c.roles[col.meta.id] ?? "exclude";
    return {
      input: { dataset: j.dataset, roles: vroles },
      config: { algorithmId: c.algorithmId, params: c.params, task: taskCfg, protocol: { kind: "predefined", splits: [{ train: j.trainIds, test: j.valIds }], refit: false, seed: c.seed } },
      evalLabel: { test: "validation" },
      dataset: j.dataset,
      warnings: j.warnings,
    };
  }
  return { input: { dataset: c.dataset, roles: c.roles }, config: { algorithmId: c.algorithmId, params: c.params, task: taskCfg, protocol: { ...c.protocol, seed: c.seed } }, evalLabel: {}, dataset: c.dataset, warnings: [] };
}

