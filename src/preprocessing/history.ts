/**
 * F-34 undo/redo for reversible dataset transformations.
 * Keeps the last 50 committed operations. Training / experiments are not undone here.
 */

import type { CanonicalDataset } from "../dataset/types";

export const FACTORY_HISTORY_LIMIT = 50;

export interface HistoryEntry {
  /** Dataset version after the committed op. */
  dataset: CanonicalDataset;
  /** Short label for the UI log. */
  label: string;
}

export interface DatasetHistory {
  /** Past states including current; undo moves backward. */
  past: HistoryEntry[];
  /** Redo stack. */
  future: HistoryEntry[];
}

export function createDatasetHistory(
  initial: CanonicalDataset | null = null,
): DatasetHistory {
  return {
    past: initial
      ? [{ dataset: initial, label: "import" }]
      : [],
    future: [],
  };
}

/** Commit a new dataset version after a reversible preprocess op. */
export function commitHistory(
  history: DatasetHistory,
  dataset: CanonicalDataset,
  label: string,
): void {
  history.past.push({ dataset, label });
  if (history.past.length > FACTORY_HISTORY_LIMIT) {
    history.past = history.past.slice(history.past.length - FACTORY_HISTORY_LIMIT);
  }
  history.future = [];
}

export function canUndo(history: DatasetHistory): boolean {
  return history.past.length > 1;
}

export function canRedo(history: DatasetHistory): boolean {
  return history.future.length > 0;
}

export function undoHistory(history: DatasetHistory): CanonicalDataset | null {
  if (!canUndo(history)) return null;
  const current = history.past.pop()!;
  history.future.push(current);
  return history.past[history.past.length - 1]!.dataset;
}

export function redoHistory(history: DatasetHistory): CanonicalDataset | null {
  if (!canRedo(history)) return null;
  const next = history.future.pop()!;
  history.past.push(next);
  return next.dataset;
}

export function resetHistory(
  history: DatasetHistory,
  dataset: CanonicalDataset | null,
): void {
  history.past = dataset ? [{ dataset, label: "import" }] : [];
  history.future = [];
}

export function historyDepth(history: DatasetHistory): number {
  return Math.max(0, history.past.length - 1);
}
