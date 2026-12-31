/**
 * Algorithm registry: the single source of truth for
 * models. Train, evaluation, prediction, search, model files and docs read
 * the specs; each spec wraps the existing Wasm wrappers in src/engine/*-api.ts.
 *
 * Conventions:
 * - Classifiers receive class ids 0..nClasses−1 and predict ids; the
 *   evaluation layer maps ids ↔ original labels (labelMapping).
 * - `predict` never refits. Probabilities are never derived from hard labels.
 */
import { withHelp } from "../core/help";
import type { FitProgress } from "../core/progress";
import type { ParamSpec, ParamValues } from "../core/params";
import { resolveParams } from "../core/params";
import type { EngineExports } from "../engine/types";

export type TaskFamily = "regression" | "classification" | "clustering" | "anomaly";
export type ResolvedTask = "regression" | "binary" | "multiclass" | "clustering" | "anomaly";

export interface FitInput {
  /** Row-major nRows × nFeatures. */
  X: number[];
  nFeatures: number;
  nRows: number;
  /** Regression: values. Classification: class ids 0..nClasses−1. */
  y?: number[];
  nClasses?: number;
  task: ResolvedTask;
  sampleWeights?: number[];
  /** Column names of X (reports, inference tables). */
  featureNames?: string[];
  /** Long fits (forests, boosting, MLP) report progress and stop on cancellation between chunks. */
  progress?: FitProgress;
}

export interface PredictOutput {
  /** Regression values, class ids, cluster labels or anomaly labels (1 inlier / −1 outlier). */
  predictions: number[];
  /** Row-major n × nClasses (classification). */
  proba?: number[];
  /** Binary: n scores for class id 1. Multiclass: n × nClasses. */
  decision?: number[];
  /** Anomaly scores (higher = more abnormal, sklearn −score_samples). */
  scores?: number[];
  width?: number;
}

export interface FitOutput<S> {
  state: S;
  /** false when an iterative solver stopped at its iteration limit; null when not iterative. */
  converged: boolean | null;
  nIter?: number;
  warnings?: string[];
}

export interface AlgorithmSpec<S = Record<string, unknown>> {
  id: string;
  version: number;
  label: string;
  family: TaskFamily;
  needsTarget: boolean;
  /** Baselines (dummy models) are hidden from algorithm lists. */
  baseline?: boolean;
  doc: { summary: string; reference?: string; notes?: string };
  params: ParamSpec[];
  supports: {
    sampleWeight: boolean;
    classWeight: boolean;
    proba: boolean | "option";
    decision: boolean;
  };
  /** Distances or gradients depend on feature scales. */
  scaleSensitive: boolean;
  /** `kind` values of saved states this spec can predict from. */
  stateKinds: string[];
  /** Task from the target; default follows the family. */
  resolveTask?(targetKind: "categorical" | "numeric", nClasses: number): ResolvedTask;
  fit(ex: EngineExports, input: FitInput, params: ParamValues): FitOutput<S>;
  predict(ex: EngineExports, state: S, X: number[]): PredictOutput;
  /** The scores behind the probabilities, when `predict` does not give them: what a calibration reads. */
  decisionOf?(ex: EngineExports, state: S, X: number[]): number[];
  introspect?(ex: EngineExports, state: S, featureNames: string[]): Record<string, unknown>;
}

const registry = new Map<string, AlgorithmSpec>();
const byKind = new Map<string, string>();

export function registerAlgorithm<S>(spec: AlgorithmSpec<S>): void {
  if (registry.has(spec.id)) throw new Error(`Algorithm already registered: ${spec.id}`);
  for (const k of spec.stateKinds) {
    if (byKind.has(k)) throw new Error(`State kind "${k}" already claimed by ${byKind.get(k)}`);
    byKind.set(k, spec.id);
  }
  registry.set(spec.id, { ...spec, params: withHelp(spec.id, spec.params) } as unknown as AlgorithmSpec);
}

export function hasAlgorithm(id: string): boolean {
  return registry.has(id);
}

export function getAlgorithm(id: string): AlgorithmSpec {
  const s = registry.get(id);
  if (!s) throw new Error(`Unknown algorithm: ${id}`);
  return s;
}

/** Specs in registration order; baselines excluded unless asked. */
export function listAlgorithms(options: { includeBaselines?: boolean } = {}): AlgorithmSpec[] {
  return [...registry.values()].filter((s) => options.includeBaselines || !s.baseline);
}

export function algorithmForStateKind(kind: string): AlgorithmSpec | null {
  const id = byKind.get(kind);
  return id ? registry.get(id)! : null;
}

/** Defaults filled in and validated against the spec's schema. */
export function resolveAlgorithmParams(spec: AlgorithmSpec, values: ParamValues = {}): ParamValues {
  return resolveParams(spec.params, values);
}

export function defaultTask(spec: AlgorithmSpec, targetKind: "categorical" | "numeric", nClasses: number): ResolvedTask {
  if (spec.resolveTask) return spec.resolveTask(targetKind, nClasses);
  switch (spec.family) {
    case "classification":
      return nClasses <= 2 ? "binary" : "multiclass";
    case "regression":
      return "regression";
    case "clustering":
      return "clustering";
    default:
      return "anomaly";
  }
}

export const isClassificationTask = (t: ResolvedTask): boolean => t === "binary" || t === "multiclass";
