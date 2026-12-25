/**
 * Workspace in the store (UI plan 2.2, U2). The engine `Workspace` (datasets, versions, roles,
 * lineage) is the persisted state.
 */
import { signal } from "@preact/signals";
import type { CanonicalDataset } from "../../dataset/types";
import {
  activeDataset,
  addDerivedDataset,
  addImportedDataset,
  renameDataset,
  commitVersion,
  createWorkspace,
  removeDataset,
  type Workspace,
} from "../../workspace/workspace";
import { legacyRevision } from "./index";
import { createDataset } from "../../dataset/canonical";
import { DEFAULT_CSV_EXPORT, type CsvExportOptions } from "../../dataset/csv-export";

export const workspace = signal<Workspace>(createWorkspace());
/** File name of the last file chosen in Import (the pre-shell page does not keep it). */
export const lastImportFileName = signal<string | null>(null);

/** Make a restored or opened workspace the session. */
export function adoptWorkspace(ws: Workspace): void {
  workspace.value = ws;
  legacyRevision.value++;
}

/**
 * The dataset a page starts with until one is chosen there: the last one imported (a dataset made
 * from another, like a split's parts or predictions, does not replace it); else the last one.
 */
export function defaultDatasetId(ws: Workspace): string | null {
  for (let i = ws.order.length - 1; i >= 0; i--) {
    const e = ws.datasets.get(ws.order[i]!);
    if (e && !e.lineage.parentId) return e.id;
  }
  return ws.order[ws.order.length - 1] ?? null;
}

export function datasetCount(ws: Workspace): number {
  return ws.order.length;
}

// ── Data workspace page actions (U5) ─────────────────────────────────────

/** CSV format of downloads when no scanned file says otherwise. */
export const csvExportOptions = signal<CsvExportOptions>({ ...DEFAULT_CSV_EXPORT });

export function renameEntry(id: string, name: string): void {
  workspace.value = renameDataset(workspace.value, id, name);
}

function freeId(ws: Workspace, base: string): string {
  let n = 2;
  while (ws.datasets.has(`${base}-${n}`)) n++;
  return `${base}-${n}`;
}

/** Copy of the active version as a new dataset whose lineage points to the original. */
export async function duplicateEntry(id: string): Promise<string> {
  const ws = workspace.value;
  const e = ws.datasets.get(id);
  if (!e) throw new Error(`Unknown dataset ${id}`);
  const src = activeDataset(ws, id);
  const newId = freeId(ws, id);
  const copy = await createDataset({ id: newId, columns: src.columns, rowCount: src.rowIds.length, rowIds: src.rowIds, parentFingerprint: src.fingerprint, ...(src.rowProvenance ? { rowProvenance: src.rowProvenance } : {}) });
  const names = new Set([...ws.datasets.values()].map((x) => x.name));
  let name = `${e.name} (copy)`;
  for (let k = 2; names.has(name); k++) name = `${e.name} (copy ${k})`;
  workspace.value = addDerivedDataset(workspace.value, { name, dataset: copy, parentId: id, parentVersion: e.activeVersion }).workspace;
  return newId;
}

/** Remove a dataset (force also removes it when others derive from it: their lineage keeps the id). */
export function deleteEntry(id: string, force = false): void {
  const ws = removeDataset(workspace.value, id, { force });
  workspace.value = ws;
}

/** Multi-dataset steps started from the Data page; the Script builder (U7) opens them pre-filled. */
export type CompositionKind = "concat" | "join" | "cross_columns" | "row_selection";
export const pendingComposition = signal<{ kind: CompositionKind; inputs: string[] } | null>(null);
