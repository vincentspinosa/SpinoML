/**
 * Train a Model core (UI plan U8, MVP M3), shared by the website and the Node.js SDK: target
 * suggestions and task detection, "What do you want to predict?", the experiment's roles, the
 * validation dataset joined with the training one, the preprocessing kept with a model, pausing,
 * checkpoint keys and names. Pure: no UI, no browser API.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { AlgorithmSpec } from "../models/registry";
import type { ParamValues } from "../core/params";
import type { Role, RoleMap } from "../workspace/roles";
import type { DatasetEntry } from "../workspace/workspace";
import type { FittedPipeline } from "../pipeline/fitted";
import type { EvaluationProtocol, ExperimentConfig, ExperimentInput } from "../evaluation/protocol";
import { resolveSelector, type ColumnSelector } from "../pipeline/selector";
import { schemaOf } from "../pipeline/schema";
import { createDataset } from "../dataset/canonical";
import { hashNumbers, type TrainingCheckpoint } from "../engine/mlp-checkpoint";
import { safeNamePart } from "./names";
import { searchableParams, suggestDimension, type Dimension, type SearchSpace } from "../search/experiment-search";
import type { Detected } from "./automation";

const TARGET_LIKE = /^(target|label|labels|y|class|classe|outcome|response|diagnosis|churn|default|survived|price)$/i;

/** Columns whose name looks like a target: suggested, never selected. */
export function targetSuggestions(ds: CanonicalDataset): string[] {
  return ds.columns.filter((c) => TARGET_LIKE.test(c.meta.name.trim())).map((c) => c.meta.id);
}

function distinctCount(c: ColumnData, cap = 64): number {
  const seen = new Set<string>();
  for (let i = 0; i < c.values.length && seen.size <= cap; i++) if (c.valid[i]) seen.add(String(c.values[i]));
  return seen.size;
}

/** Task detected from the target type. An Integer target is ambiguous (counts or classes?). */
export function detectTask(col: ColumnData): Detected<"regression" | "classification"> {
  const ty = col.meta.storedType;
  if (ty === "Categorical" || ty === "Text" || ty === "Boolean") return { value: "classification", confidence: 1, evidence: `“${col.meta.name}” holds categories (${ty}).` };
  if (ty === "Float") return { value: "regression", confidence: 1, evidence: `“${col.meta.name}” holds decimal numbers.` };
  if (ty === "Integer") {
    const k = distinctCount(col);
    return {
      value: k <= 20 ? "classification" : "regression",
      confidence: 0.5,
      ambiguous: true,
      evidence: `“${col.meta.name}” holds whole numbers (${k > 64 ? "more than 64" : k} distinct values): they can be classes or quantities.`,
    };
  }
  return { value: "regression", confidence: 0.5, ambiguous: true, evidence: `“${col.meta.name}” is ${ty}.` };
}

// ── "What do you want to predict?" (Plan MVP Improvement §0, M6.3) ─────────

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

/** Workspace roles with the chosen target, and the features chosen in the selector (others excluded). */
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

// ── Validation dataset (D7) ──────────────────────────────────────────────

/** Training and validation datasets as one dataset (row ids kept apart) with the predefined split. */
export async function joinForValidation(train: CanonicalDataset, val: CanonicalDataset): Promise<{ dataset: CanonicalDataset; trainIds: string[]; valIds: string[] }> {
  const columns: ColumnData[] = [];
  const missing: string[] = [];
  for (const c of train.columns) {
    const v = val.columns.find((x) => x.meta.name === c.meta.name);
    if (!v) {
      missing.push(c.meta.name);
      continue;
    }
    if (v.meta.storedType !== c.meta.storedType) throw new Error(`“${c.meta.name}” is ${c.meta.storedType} in the training dataset and ${v.meta.storedType} in the validation dataset.`);
    const categories = c.meta.categories || v.meta.categories ? [...new Set([...(c.meta.categories ?? []), ...(v.meta.categories ?? [])])] : undefined;
    columns.push({ meta: { ...c.meta, ...(categories ? { categories } : {}) }, valid: [...c.valid, ...v.valid], values: [...(c.values as unknown[]), ...(v.values as unknown[])] as ColumnData["values"] });
  }
  if (missing.length) throw new Error(`The validation dataset has no column ${missing.map((m) => `“${m}”`).join(", ")}.`);
  const trainIds = train.rowIds.map((r) => `train:${r}`);
  const valIds = val.rowIds.map((r) => `validation:${r}`);
  const dataset = await createDataset({ id: `${train.id}+${val.id}`, columns, rowCount: trainIds.length + valIds.length, rowIds: [...trainIds, ...valIds] });
  return { dataset, trainIds, valIds };
}

// ── Preprocessing kept with the model ───────────────────────────────────

export interface TrainingPreprocessing {
  /** The fitted preprocessing that made the training dataset (Preprocessing runs): kept in the model file. */
  fitted: FittedPipeline | null;
  /** The dataset was preprocessed, but its preprocessing cannot be kept (why). */
  unknown: string | null;
}

/** How a dataset version was made from the data as imported (the model file keeps it, for new raw data). */
export function preprocessingOf(entry: DatasetEntry, version: number): TrainingPreprocessing {
  const p = entry.versions.find((v) => v.version === version)?.prep;
  return p?.kind === "fitted" ? { fitted: p.fitted, unknown: null } : { fitted: null, unknown: p?.kind === "unknown" ? p.reason : null };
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
  /** Train a Model › "Use a validation dataset" (null: split the training data). */
  validation: CanonicalDataset | null;
}): Promise<{ input: ExperimentInput; config: ExperimentConfig; evalLabel: Record<string, string>; dataset: CanonicalDataset }> {
  const taskCfg: ExperimentConfig["task"] = c.task === "regression" || c.task === "classification" ? c.task : "auto";
  if (c.validation) {
    const j = await joinForValidation(c.dataset, c.validation);
    const vroles: Record<string, Role> = {};
    for (const col of j.dataset.columns) vroles[col.meta.id] = c.roles[col.meta.id] ?? "exclude";
    return {
      input: { dataset: j.dataset, roles: vroles },
      config: { algorithmId: c.algorithmId, params: c.params, task: taskCfg, protocol: { kind: "predefined", splits: [{ train: j.trainIds, test: j.valIds }], refit: false, seed: c.seed } },
      evalLabel: { test: "validation" },
      dataset: j.dataset,
    };
  }
  return { input: { dataset: c.dataset, roles: c.roles }, config: { algorithmId: c.algorithmId, params: c.params, task: taskCfg, protocol: { ...c.protocol, seed: c.seed } }, evalLabel: {}, dataset: c.dataset };
}

// ── Hyperparameter search ─────────────────────────────────────────────────

/** One searchable setting: searched or not, and its range. */
export interface SpaceEntry {
  on: boolean;
  dim: Dimension;
}

/** Each searchable parameter with its suggested range (off by default), the saved entries first. */
export function spaceForCore(a: AlgorithmSpec, saved: Record<string, SpaceEntry>): Record<string, SpaceEntry> {
  const out: Record<string, SpaceEntry> = {};
  for (const p of searchableParams(a)) {
    const dim = suggestDimension(p);
    if (saved[p.name]) out[p.name] = saved[p.name]!;
    else if (dim) out[p.name] = { on: false, dim };
  }
  return out;
}

/** The searched settings only. */
export function activeSpaceOf(entries: Record<string, SpaceEntry>): SearchSpace {
  const out: SearchSpace = {};
  for (const [k, e] of Object.entries(entries)) if (e.on) out[k] = e.dim;
  return out;
}

/** Folds of one candidate's evaluation (null protocol: a separate validation dataset, one fold). */
export function foldsPerCandidateOf(p: EvaluationProtocol | null, rows: number): number {
  if (!p) return 1;
  switch (p.kind) {
    case "kfold":
    case "stratified_kfold":
    case "group_kfold":
    case "time_series_cv":
      return p.nFolds ?? 5;
    case "repeated_kfold":
      return (p.nFolds ?? 5) * (p.nRepeats ?? 3);
    case "leave_one_out":
      return rows;
    default:
      return 1;
  }
}
