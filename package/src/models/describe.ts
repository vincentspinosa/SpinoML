/** The models and the metrics described as plain JSON (forms, menus, help texts of an application). */
import { METRIC_MEANING } from "../../../src/core/help";
import { MODEL_CLASS_NAMES } from "../internal/names.generated";
import { getMetric, listMetrics as registeredMetrics, type MetricTask } from "../../../src/metrics/registry";
import "../../../src/metrics/specs";
import { getAlgorithm, hasAlgorithm, listAlgorithms } from "../../../src/models/registry";
import "../../../src/models/specs";
import { parameterInfo, type ParameterInfo } from "../internal/describe";
import { OptionError } from "../internal/errors";
import { closest } from "../internal/options";

export interface ModelInfo {
  algorithmId: string;
  label: string;
  /** "regression", "classification", "clustering" or "anomaly". */
  family: string;
  summary: string;
  /** What it was tested against. */
  reference: string | null;
  notes: string | null;
  needsTarget: boolean;
  baseline: boolean;
  /** Its features should be on comparable scales. */
  scaleSensitive: boolean;
  parameters: ParameterInfo[];
}

/** Everything about a model: what it does, and every setting with its type, default, limits and help. */
export function describeModel(model: string): ModelInfo {
  // "RandomForestClassifier", as in the code, or its id "random_forest_classifier".
  const algorithmId = typeof model === "string" ? (listAlgorithms({ includeBaselines: true }).find((a) => MODEL_CLASS_NAMES[a.id] === model)?.id ?? model) : model;
  if (typeof algorithmId !== "string" || !hasAlgorithm(algorithmId)) {
    const c = typeof algorithmId === "string" ? closest(algorithmId, listAlgorithms({ includeBaselines: true }).map((a) => a.id)) : [];
    throw new OptionError(`describeModel: unknown algorithm ${JSON.stringify(algorithmId)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { algorithmId, suggestions: c });
  }
  const a = getAlgorithm(algorithmId);
  return {
    algorithmId: a.id,
    label: a.label,
    family: a.family,
    summary: a.doc.summary,
    reference: a.doc.reference ?? null,
    notes: a.doc.notes ?? null,
    needsTarget: a.needsTarget,
    baseline: !!a.baseline,
    scaleSensitive: a.scaleSensitive,
    parameters: a.params.map((p) => parameterInfo(p)),
  };
}

export interface MetricInfo {
  metricId: string;
  label: string;
  /** How to read it, in simple words. */
  meaning: string;
  formula: string;
  /** The library function it was tested against. */
  reference: string;
  range: string;
  note: string | null;
  /** The tasks it applies to. */
  tasks: MetricTask[];
  /** Which values are better ("none": neither). */
  direction: "higher" | "lower" | "none";
}

const TASKS: readonly MetricTask[] = ["regression", "binary", "multiclass", "clustering", "anomaly"];

/** The metrics, of one task or all: formula, range, direction and reference. */
export function listMetrics(task?: MetricTask): MetricInfo[] {
  if (task !== undefined && !TASKS.includes(task)) throw new OptionError(`listMetrics: the task is ${TASKS.map((x) => `"${x}"`).join(", ")}.`, { option: "task" });
  return registeredMetrics()
    .filter((m) => task === undefined || m.tasks.includes(task))
    .map(({ id }) => {
      const m = getMetric(id);
      return { metricId: m.id, label: m.label, meaning: METRIC_MEANING[m.id] ?? m.label, formula: m.doc.formula, reference: m.doc.reference, range: m.doc.range, note: m.doc.note ?? null, tasks: [...m.tasks], direction: m.direction };
    });
}
