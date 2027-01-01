/**
 * What stands in the way of a training (`Model.preflight`, `train`): the task in force, what stops the
 * fit (blockers), the problems of the dataset, and the memory note.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import { cellText } from "../dataset/datetime-text";
import type { EngineExports } from "../engine/types";
import type { AlgorithmSpec } from "../models/registry";
import { datasetSize, WARN_BYTES, WARN_CELLS } from "../dataset/memory";
import { t } from "../i18n/translate";
import { dataIssues } from "./data-issues";
import { algorithmFits } from "./training";
import { numbersNeeded } from "../training/matrix";

export type TrainTask = "regression" | "classification" | "unsupervised";

/** The task in force: no target → unsupervised; the task that was given; else that of the target's type (none for whole numbers, counts or classes, and for dates). */
export function taskInForce(target: ColumnData | null, choice: "regression" | "classification" | null): TrainTask | null {
  if (!target) return "unsupervised";
  if (choice) return choice;
  const type = target.meta.storedType;
  if (type === "Categorical" || type === "Text" || type === "Boolean") return "classification";
  return type === "Float" ? "regression" : null;
}

export interface Blocker {
  id: string;
  text: string;
}

/** What stops the training. */
export function trainBlockersCore(c: {
  algorithm: AlgorithmSpec;
  targetId: string | null;
  task: TrainTask | null;
  featureIds: readonly string[];
  /** A script runs before the model: it can make the features (the past values of the target, for example). */
  fromScript: boolean;
  nonNumeric: readonly ColumnData[];
}): Blocker[] {
  const out: Blocker[] = [];
  const a = c.algorithm;
  if (a.needsTarget && !c.targetId) out.push({ id: "target", text: "Choose the column to predict (target)." });
  if (c.targetId && c.task === null) out.push({ id: "task", text: "Choose whether the target holds classes or quantities." });
  if (!algorithmFits(a, c.task)) out.push({ id: "fit", text: `“${a.label}” does not do ${c.task === "unsupervised" ? "learning without a target" : c.task}.` });
  if (!c.featureIds.length && !c.fromScript) out.push({ id: "features", text: "Choose at least one feature column." });
  if (c.nonNumeric.length) out.push({ id: "non_numeric", text: numbersNeeded(c.nonNumeric.map((x) => x.meta.name)) });
  return out;
}

export interface DatasetProblem {
  id: string;
  text: string;
}

const mib = (bytes: number) => (bytes / (1024 * 1024)).toFixed(1);

/** Above the size warnings, the computation may be slow or run out of memory. */
function sizeWarning(size: { bytes: number; cells: number }): "memory" | "cells" | null {
  return size.bytes > WARN_BYTES ? "memory" : size.cells > WARN_CELLS ? "cells" : null;
}

/** The target column: missing values (those rows cannot train) or a single value (nothing to learn). */
export function targetProblems(ds: CanonicalDataset, target: string | null): DatasetProblem[] {
  if (!target) return [];
  const col = (ds.columns.find((c) => c.meta.id === target) ?? ds.columns.find((c) => c.meta.name === target));
  if (!col) return [];
  const out: DatasetProblem[] = [];
  const missing = col.valid.filter((v) => !v).length;
  if (missing) out.push({ id: "target-missing", text: t("data.targetMissing", { name: col.meta.name, n: missing }) });
  const seen = new Set<string>();
  col.values.forEach((v, i) => {
    if (col.valid[i] && seen.size < 2) seen.add(cellText(v));
  });
  if (seen.size === 1) out.push({ id: "target-single", text: t("data.targetSingle", { name: col.meta.name }) });
  return out;
}

/** Everything that will get in the way of training on this dataset. */
export function trainProblemsCore(ds: CanonicalDataset, ex: EngineExports | null, ctx: { features: string[] | null; target: string | null; scaleSensitive: boolean }): DatasetProblem[] {
  const size = datasetSize(ds);
  const large = sizeWarning(size);
  return [
    ...(large ? [{ id: "size", text: large === "memory" ? t("data.sizeMemory", { mib: mib(size.bytes) }) : t("data.sizeCells") }] : []),
    ...targetProblems(ds, ctx.target),
    ...dataIssues(ds, ex, ctx, t),
  ];
}

/** The memory of a dataset (as a text), and its warning (null: none). */
export function memoryNoteCore(ds: CanonicalDataset): { size: string; warning: string | null } {
  const size = datasetSize(ds);
  const large = sizeWarning(size);
  return {
    size: size.bytes >= 1024 * 1024 ? `${mib(size.bytes)} MiB` : `${Math.max(1, Math.round(size.bytes / 1024))} KiB`,
    warning: large === "memory" ? t("size.warnMemory") : large === "cells" ? t("size.warnCells") : null,
  };
}
