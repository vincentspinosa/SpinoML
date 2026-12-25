/**
 * Train a Model pre-flight (UI plan U8, MVP M4.5), shared by the website and the Node.js SDK
 * (`Model.preflight`, `train`): the task in force, what stops the fit (blockers), the dataset
 * problems shown under the dataset select, and the memory note. Pure: the size thresholds and the
 * engine are given, no UI state.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { AlgorithmSpec } from "../models/registry";
import { estimateMemoryBytes, evaluateResourceWarning } from "../settings/defaults";
import { t } from "../i18n/translate";
import { workflowIssues } from "./workflow-issues";
import { algorithmFits, detectTask } from "./training";

export type TrainTask = "regression" | "classification" | "unsupervised";

/** The task in force: no target → unsupervised; the user's choice; else the detection (none while an Integer target awaits a choice). */
export function taskInForce(target: ColumnData | null, choice: "regression" | "classification" | null): TrainTask | null {
  if (!target) return "unsupervised";
  if (choice) return choice;
  const d = detectTask(target);
  return d.ambiguous ? null : d.value;
}

export interface Blocker {
  id: string;
  text: string;
}

/** What stops the fit (Train › pre-flight, the red lines). */
export function trainBlockersCore(c: {
  /** The training dataset (null: none chosen). */
  datasetName: string | null;
  needsFixing: boolean;
  algorithm: AlgorithmSpec | null;
  targetId: string | null;
  task: TrainTask | null;
  featureIds: readonly string[];
  nonNumeric: readonly ColumnData[];
  /** "Use a validation dataset" without one chosen. */
  validationMissing: boolean;
}): Blocker[] {
  const out: Blocker[] = [];
  if (c.datasetName === null) return [{ id: "data", text: "Import a dataset first." }];
  if (c.needsFixing) return [{ id: "needs-fixing", text: `“${c.datasetName}” needs fixing first (Data › Fix Dataset).` }];
  const a = c.algorithm;
  if (!a) out.push({ id: "algorithm", text: "Choose an algorithm." });
  if (a?.needsTarget && !c.targetId) out.push({ id: "target", text: "Choose the column to predict (target)." });
  if (c.targetId && c.task === null) out.push({ id: "task", text: "Choose whether the target holds classes or quantities." });
  if (a && !algorithmFits(a, c.task)) out.push({ id: "fit", text: `“${a.label}” does not do ${c.task === "unsupervised" ? "learning without a target" : c.task}.` });
  if (!c.featureIds.length) out.push({ id: "features", text: "Choose at least one feature column." });
  const nonNum = c.nonNumeric;
  if (nonNum.length) out.push({ id: "non_numeric", text: `The models need numbers: ${nonNum.map((x) => `“${x.meta.name}”`).join(", ")} ${nonNum.length > 1 ? "are" : "is"} not numeric.` });
  if (c.validationMissing) out.push({ id: "validation", text: "Choose the validation dataset." });
  return out;
}

export interface SizeThresholds {
  memoryWarnBytes: number;
  cellWarnProduct: number;
}

export interface DatasetProblem {
  id: string;
  text: string;
  /** Where it is solved (null: here, with the choices of this page). */
  fix: "prepare" | "import" | "fix" | null;
}

/** Above the size warnings: the computation may be slow or run out of memory. */
export function sizeProblemCore(ds: CanonicalDataset, th: SizeThresholds): DatasetProblem | null {
  const w = evaluateResourceWarning(ds, th);
  if (!w.memory && !w.cells) return null;
  const mib = (estimateMemoryBytes(ds).bytes / (1024 * 1024)).toFixed(1);
  return { id: "size", text: w.memory ? t("dp.sizeMemory", { mib }) : t("dp.sizeCells"), fix: null };
}

/** The target column: missing values (those rows cannot train) or a single value (nothing to learn). */
export function targetProblems(ds: CanonicalDataset, target: string | null): DatasetProblem[] {
  if (!target) return [];
  const col = ds.columns.find((c) => c.meta.id === target || c.meta.name === target);
  if (!col) return [];
  const out: DatasetProblem[] = [];
  const missing = col.valid.filter((v) => !v).length;
  if (missing) out.push({ id: "target-missing", text: t("dp.targetMissing", { name: col.meta.name, n: missing }), fix: "prepare" });
  const seen = new Set<string>();
  col.values.forEach((v, i) => {
    if (col.valid[i] && seen.size < 2) seen.add(String(v));
  });
  if (seen.size === 1) out.push({ id: "target-single", text: t("dp.targetSingle", { name: col.meta.name }), fix: "prepare" });
  return out;
}

/** Create & Train: everything that will get in the way of training on this dataset. */
export function trainProblemsCore(ds: CanonicalDataset, ex: EngineExports | null, ctx: { features: string[] | null; target: string | null; scaleSensitive: boolean }, th: SizeThresholds): DatasetProblem[] {
  const out: DatasetProblem[] = [];
  const size = sizeProblemCore(ds, th);
  if (size) out.push(size);
  out.push(...targetProblems(ds, ctx.target));
  for (const i of workflowIssues(ds, ex, ctx, t)) out.push({ id: i.id, text: i.text, fix: i.fix });
  return out;
}

/** Memory estimate of a dataset against the size warnings (F-32): text and whether to warn (Train's size line). */
export function memoryNoteCore(ds: CanonicalDataset, th: SizeThresholds): { mib: string; size: string; warn: string | null } {
  const est = estimateMemoryBytes(ds);
  const w = evaluateResourceWarning(ds, th);
  const mib = (est.bytes / (1024 * 1024)).toFixed(1);
  const size = est.bytes >= 1024 * 1024 ? `${mib} MiB` : `${Math.max(1, Math.round(est.bytes / 1024))} KiB`;
  const warn = w.memory ? t("status.mem.warnMemory") : w.cells ? t("status.mem.warnCells") : null;
  return { mib, size, warn };
}
