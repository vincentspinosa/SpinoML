/**
 * Workspace: several datasets, each with immutable versions, column roles and
 * lineage (engines plan, Phase 4). Pure functions — every update returns a new
 * Workspace; the previous one stays valid (undo, history).
 * Version payloads are CanonicalDataset (already versioned + fingerprinted).
 */
import type { RawTable } from "../preprocessing/fix/steps";
import type { CanonicalDataset } from "../dataset/types";
import type { ImportDetections, ResolvedImportSettings } from "../preprocessing/import/settings";
import { defaultRoles, reconcileRoles, setColumnRole, type Role, type RoleMap } from "./roles";
import type { VersionPrep } from "../pipeline/lineage";

export type DatasetOrigin = "import" | "derived" | "partition";

export interface Lineage {
  parentId: string | null;
  parentVersion: number | null;
  /** Script (pipeline) and step that produced it, when known (Phase 5). */
  scriptId: string | null;
  stepIndex: number | null;
  /** For partitions: "train" / "validation" / "test" / fold name. */
  partition?: string;
}

export interface DatasetVersion {
  /** = dataset.version (CanonicalDataset counter). */
  version: number;
  dataset: CanonicalDataset;
  createdAt: string;
  note?: string;
  scriptId?: string | null;
  stepIndex?: number | null;
  /** How this version was made from the data as imported (Preprocessing runs); absent: not preprocessed here. */
  prep?: VersionPrep;
}

export interface ImportRecord {
  /** Explicit settings: re-importing the same bytes gives the same dataset. */
  settings: ResolvedImportSettings;
  detections?: ImportDetections;
  source: { fileName: string; byteLength: number; sha256: string | null };
}

export interface DatasetEntry {
  id: string;
  name: string;
  origin: DatasetOrigin;
  importRecord?: ImportRecord;
  versions: readonly DatasetVersion[];
  activeVersion: number;
  /** Roles of the ACTIVE version's columns. */
  roles: RoleMap;
  lineage: Lineage;
  /**
   * The file could not be typed (Plan MVP Improvement §2.7): the dataset holds its fields as text,
   * `raw` keeps the table as read (ragged rows included) for Fix Dataset. Usable only in Fix
   * Dataset and the Datasets view until fixed.
   */
  needsFixing?: { reasons: string[]; raw: RawTable };
  /** The Fix script that last changed this dataset in memory (Origin: "fixed by …"). */
  fixedBy?: string;
}

export interface Workspace {
  datasets: ReadonlyMap<string, DatasetEntry>;
  /** Display order of dataset ids. */
  order: readonly string[];
}

export class WorkspaceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "WorkspaceError";
  }
}

const NO_LINEAGE: Lineage = { parentId: null, parentVersion: null, scriptId: null, stepIndex: null };

function now(at?: string): string {
  return at ?? new Date().toISOString();
}

export function createWorkspace(): Workspace {
  return { datasets: new Map(), order: [] };
}

function put(ws: Workspace, entry: DatasetEntry, isNew: boolean): Workspace {
  const datasets = new Map(ws.datasets);
  datasets.set(entry.id, entry);
  return { datasets, order: isNew ? [...ws.order, entry.id] : ws.order };
}

export function getEntry(ws: Workspace, id: string): DatasetEntry {
  const e = ws.datasets.get(id);
  if (!e) throw new WorkspaceError(`Unknown dataset: ${id}`);
  return e;
}

export function activeDataset(ws: Workspace, id: string): CanonicalDataset {
  const e = getEntry(ws, id);
  const v = e.versions.find((x) => x.version === e.activeVersion);
  if (!v) throw new WorkspaceError(`Dataset ${id} has no version ${e.activeVersion}`);
  return v.dataset;
}

function addEntry(
  ws: Workspace,
  args: {
    name: string;
    dataset: CanonicalDataset;
    origin: DatasetOrigin;
    lineage: Lineage;
    roles: RoleMap;
    importRecord?: ImportRecord;
    createdAt?: string;
    note?: string;
    prep?: VersionPrep;
  },
): { workspace: Workspace; entry: DatasetEntry } {
  const id = args.dataset.id;
  if (ws.datasets.has(id)) throw new WorkspaceError(`Dataset id already in the workspace: ${id}`);
  const entry: DatasetEntry = {
    id,
    name: args.name,
    origin: args.origin,
    ...(args.importRecord ? { importRecord: args.importRecord } : {}),
    versions: [
      {
        version: args.dataset.version,
        dataset: args.dataset,
        createdAt: now(args.createdAt),
        ...(args.note ? { note: args.note } : {}),
        ...(args.prep ? { prep: args.prep } : {}),
      },
    ],
    activeVersion: args.dataset.version,
    roles: args.roles,
    lineage: args.lineage,
  };
  return { workspace: put(ws, entry, true), entry };
}

/** A freshly imported dataset (roles from inference). */
export function addImportedDataset(
  ws: Workspace,
  args: { name: string; dataset: CanonicalDataset; importRecord?: ImportRecord; createdAt?: string },
): { workspace: Workspace; entry: DatasetEntry } {
  return addEntry(ws, {
    ...args,
    origin: "import",
    lineage: NO_LINEAGE,
    roles: defaultRoles(args.dataset),
  });
}

/**
 * A new dataset computed from another one (join, aggregation, partition…).
 * Roles are inherited from the parent's active roles where the columns exist.
 */
export function addDerivedDataset(
  ws: Workspace,
  args: {
    name: string;
    dataset: CanonicalDataset;
    parentId: string;
    parentVersion?: number;
    origin?: "derived" | "partition";
    scriptId?: string | null;
    stepIndex?: number | null;
    partition?: string;
    createdAt?: string;
    prep?: VersionPrep;
  },
): { workspace: Workspace; entry: DatasetEntry } {
  const parent = getEntry(ws, args.parentId);
  const parentVersion = args.parentVersion ?? parent.activeVersion;
  if (!parent.versions.some((v) => v.version === parentVersion)) {
    throw new WorkspaceError(`Dataset ${args.parentId} has no version ${parentVersion}`);
  }
  return addEntry(ws, {
    name: args.name,
    dataset: args.dataset,
    origin: args.origin ?? "derived",
    lineage: {
      parentId: args.parentId,
      parentVersion,
      scriptId: args.scriptId ?? null,
      stepIndex: args.stepIndex ?? null,
      ...(args.partition ? { partition: args.partition } : {}),
    },
    roles: reconcileRoles(parent.roles, args.dataset),
    ...(args.createdAt ? { createdAt: args.createdAt } : {}),
    ...(args.prep ? { prep: args.prep } : {}),
  });
}

/**
 * Append a new version (a transformed CanonicalDataset with the same id) and
 * make it active. Roles carry over for columns that still exist.
 */
export function commitVersion(
  ws: Workspace,
  id: string,
  dataset: CanonicalDataset,
  meta: { note?: string; scriptId?: string | null; stepIndex?: number | null; createdAt?: string; prep?: VersionPrep } = {},
): Workspace {
  const e = getEntry(ws, id);
  if (dataset.id !== id) throw new WorkspaceError(`Version belongs to dataset ${dataset.id}, not ${id}`);
  if (e.versions.some((v) => v.version === dataset.version)) {
    throw new WorkspaceError(`Dataset ${id} already has a version ${dataset.version}`);
  }
  const v: DatasetVersion = {
    version: dataset.version,
    dataset,
    createdAt: now(meta.createdAt),
    ...(meta.note ? { note: meta.note } : {}),
    ...(meta.scriptId !== undefined ? { scriptId: meta.scriptId } : {}),
    ...(meta.stepIndex !== undefined ? { stepIndex: meta.stepIndex } : {}),
    ...(meta.prep ? { prep: meta.prep } : {}),
  };
  return put(
    ws,
    { ...e, versions: [...e.versions, v], activeVersion: dataset.version, roles: reconcileRoles(e.roles, dataset) },
    false,
  );
}

/**
 * An imported dataset scanned again with other settings (Plan MVP Improvement §2.7): the session's
 * dataset is updated, keeping its id (pages that use it keep it). While it has one version and no
 * derived dataset, the new content replaces it; otherwise it is added as a new version.
 */
export function replaceImported(ws: Workspace, id: string, dataset: CanonicalDataset, importRecord?: ImportRecord, createdAt?: string): Workspace {
  const e = getEntry(ws, id);
  if (dataset.id !== id) throw new WorkspaceError(`Version belongs to dataset ${dataset.id}, not ${id}`);
  if (e.versions.length === 1 && !childrenOf(ws, id).length) {
    const v: DatasetVersion = { version: dataset.version, dataset, createdAt: now(createdAt) };
    return put(ws, { ...e, versions: [v], activeVersion: dataset.version, roles: reconcileRoles(e.roles, dataset), ...(importRecord ? { importRecord } : {}) }, false);
  }
  const next = commitVersion(ws, id, dataset, { note: "Import settings changed", ...(createdAt ? { createdAt } : {}) });
  return importRecord ? put(next, { ...getEntry(next, id), importRecord }, false) : next;
}

/** Go back (or forward) to another stored version; roles are reconciled to its columns. */
export function setActiveVersion(ws: Workspace, id: string, version: number): Workspace {
  const e = getEntry(ws, id);
  const v = e.versions.find((x) => x.version === version);
  if (!v) throw new WorkspaceError(`Dataset ${id} has no version ${version}`);
  return put(ws, { ...e, activeVersion: version, roles: reconcileRoles(e.roles, v.dataset) }, false);
}

export function setRole(
  ws: Workspace,
  id: string,
  columnId: string,
  role: Role,
): { workspace: Workspace; displaced: string[] } {
  const e = getEntry(ws, id);
  const r = setColumnRole(e.roles, columnId, role);
  return { workspace: put(ws, { ...e, roles: r.roles }, false), displaced: r.displaced };
}

export function replaceRoles(ws: Workspace, id: string, roles: RoleMap): Workspace {
  const e = getEntry(ws, id);
  const ds = activeDataset(ws, id);
  const ids = new Set(ds.columns.map((c) => c.meta.id));
  for (const k of Object.keys(roles)) if (!ids.has(k)) throw new WorkspaceError(`Unknown column id: ${k}`);
  return put(ws, { ...e, roles: reconcileRoles(roles, ds) }, false);
}

export function renameDataset(ws: Workspace, id: string, name: string): Workspace {
  const n = name.trim();
  if (!n) throw new WorkspaceError("Dataset name cannot be empty");
  return put(ws, { ...getEntry(ws, id), name: n }, false);
}

/** Datasets derived (directly) from `id`. */
export function childrenOf(ws: Workspace, id: string): string[] {
  return ws.order.filter((k) => ws.datasets.get(k)!.lineage.parentId === id);
}

/** Remove a dataset. Refused while other datasets derive from it, unless `force`. */
export function removeDataset(ws: Workspace, id: string, opts: { force?: boolean } = {}): Workspace {
  getEntry(ws, id);
  const kids = childrenOf(ws, id);
  if (kids.length && !opts.force) {
    throw new WorkspaceError(`Dataset ${id} has derived datasets (${kids.join(", ")}); remove them first or force.`);
  }
  const datasets = new Map(ws.datasets);
  datasets.delete(id);
  return { datasets, order: ws.order.filter((k) => k !== id) };
}

/** Ancestry from the dataset up to its import: [{ id, version }, …]. */
export function lineageChain(ws: Workspace, id: string): Array<{ id: string; version: number | null }> {
  const out: Array<{ id: string; version: number | null }> = [];
  let cur: string | null = id;
  let ver: number | null = getEntry(ws, id).activeVersion;
  const seen = new Set<string>();
  while (cur && !seen.has(cur)) {
    seen.add(cur);
    out.push({ id: cur, version: ver });
    const e = ws.datasets.get(cur);
    if (!e) break;
    ver = e.lineage.parentVersion;
    cur = e.lineage.parentId;
  }
  return out;
}

/** Mark a dataset as needing a fix, or clear the mark (null); `fixedBy` names the Fix script that fixed it. */
export function setFixState(ws: Workspace, id: string, patch: { needsFixing?: DatasetEntry["needsFixing"] | null; fixedBy?: string | null }): Workspace {
  const e = getEntry(ws, id);
  const next: DatasetEntry = { ...e };
  if (patch.needsFixing !== undefined) {
    if (patch.needsFixing) next.needsFixing = patch.needsFixing;
    else delete next.needsFixing;
  }
  if (patch.fixedBy !== undefined) {
    if (patch.fixedBy) next.fixedBy = patch.fixedBy;
    else delete next.fixedBy;
  }
  return put(ws, next, false);
}
