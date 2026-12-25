/**
 * Workspace ⇄ project ZIP (engines plan, Phase 4). Every stored version is a
 * dataset file (`datasets/<id>__v<version>.json`, SHA-256 in the manifest,
 * fingerprint re-checked on load); `workspace.json` holds names, origins,
 * roles, lineage, active versions and import settings.
 */
import type { CanonicalDataset } from "../dataset/types";
import { buildProject, parseProject, type SpinomlProject } from "../project/project";
import type { Role } from "./roles";
import { ROLES } from "./roles";
import type { DatasetEntry, DatasetVersion, ImportRecord, Lineage, Workspace } from "./workspace";
import { WorkspaceError } from "./workspace";

export const WORKSPACE_SCHEMA_VERSION = "1.0.0" as const;

interface WorkspaceFileVersion {
  version: number;
  key: string;
  fingerprint: string;
  createdAt: string;
  note?: string;
  scriptId?: string | null;
  stepIndex?: number | null;
}

interface WorkspaceFileEntry {
  id: string;
  name: string;
  origin: DatasetEntry["origin"];
  activeVersion: number;
  roles: Record<string, Role>;
  lineage: Lineage;
  importRecord?: ImportRecord;
  needsFixing?: DatasetEntry["needsFixing"];
  fixedBy?: string;
  versions: WorkspaceFileVersion[];
}

export interface WorkspaceFile {
  kind: "spinoml-workspace";
  schemaVersion: typeof WORKSPACE_SCHEMA_VERSION;
  order: string[];
  datasets: WorkspaceFileEntry[];
}

/** File key of a dataset version; ids are restricted to a safe charset. */
export function versionKey(id: string, version: number): string {
  if (!/^[A-Za-z0-9_.-]+$/.test(id)) {
    throw new WorkspaceError(`Dataset id "${id}" cannot be used in a file name (A–Z, 0–9, _ . -)`);
  }
  return `${id}__v${version}`;
}

/**
 * Datasets (by file key) and workspace.json text for buildProject.
 * versions: "all" keeps the whole history; "active" only active versions.
 */
export function workspaceToProjectParts(
  ws: Workspace,
  options: { versions?: "all" | "active" } = {},
): { datasets: Record<string, CanonicalDataset>; workspace: string } {
  const keep = options.versions ?? "all";
  const datasets: Record<string, CanonicalDataset> = {};
  const entries: WorkspaceFileEntry[] = [];
  for (const id of ws.order) {
    const e = ws.datasets.get(id)!;
    const versions = e.versions.filter((v) => keep === "all" || v.version === e.activeVersion);
    const fileVersions: WorkspaceFileVersion[] = versions.map((v) => {
      const key = versionKey(e.id, v.version);
      datasets[key] = v.dataset;
      return {
        version: v.version,
        key,
        fingerprint: v.dataset.fingerprint,
        createdAt: v.createdAt,
        ...(v.note ? { note: v.note } : {}),
        ...(v.scriptId !== undefined ? { scriptId: v.scriptId } : {}),
        ...(v.stepIndex !== undefined ? { stepIndex: v.stepIndex } : {}),
      };
    });
    entries.push({
      id: e.id,
      name: e.name,
      origin: e.origin,
      activeVersion: e.activeVersion,
      roles: { ...e.roles },
      lineage: e.lineage,
      ...(e.importRecord ? { importRecord: e.importRecord } : {}),
      ...(e.needsFixing ? { needsFixing: e.needsFixing } : {}),
      ...(e.fixedBy ? { fixedBy: e.fixedBy } : {}),
      versions: fileVersions,
    });
  }
  const file: WorkspaceFile = {
    kind: "spinoml-workspace",
    schemaVersion: WORKSPACE_SCHEMA_VERSION,
    order: [...ws.order],
    datasets: entries,
  };
  return { datasets, workspace: `${JSON.stringify(file, null, 1)}\n` };
}

/** Rebuild the workspace from a parsed project (datasets already digest/fingerprint-checked). */
export function workspaceFromProject(project: SpinomlProject): Workspace {
  if (!project.workspace) throw new WorkspaceError("Project has no workspace.json");
  const file = JSON.parse(project.workspace) as WorkspaceFile;
  if (file.kind !== "spinoml-workspace") throw new WorkspaceError('workspace.json kind must be "spinoml-workspace"');
  if (String(file.schemaVersion).split(".")[0] !== WORKSPACE_SCHEMA_VERSION.split(".")[0]) {
    throw new WorkspaceError(`Unsupported workspace schema ${file.schemaVersion}`);
  }
  const datasets = new Map<string, DatasetEntry>();
  for (const fe of file.datasets) {
    const versions: DatasetVersion[] = fe.versions.map((fv) => {
      const ds = project.datasets[fv.key];
      if (!ds) throw new WorkspaceError(`workspace.json lists a missing dataset file: ${fv.key}`);
      if (ds.fingerprint !== fv.fingerprint) {
        throw new WorkspaceError(`Fingerprint mismatch for ${fv.key} — refusing tampered workspace`);
      }
      if (ds.id !== fe.id || ds.version !== fv.version) {
        throw new WorkspaceError(`Dataset file ${fv.key} does not hold ${fe.id} v${fv.version}`);
      }
      return {
        version: fv.version,
        dataset: ds,
        createdAt: fv.createdAt,
        ...(fv.note ? { note: fv.note } : {}),
        ...(fv.scriptId !== undefined ? { scriptId: fv.scriptId } : {}),
        ...(fv.stepIndex !== undefined ? { stepIndex: fv.stepIndex } : {}),
      };
    });
    if (!versions.some((v) => v.version === fe.activeVersion)) {
      throw new WorkspaceError(`Active version ${fe.activeVersion} of ${fe.id} is not stored`);
    }
    for (const r of Object.values(fe.roles)) {
      if (!(ROLES as readonly string[]).includes(r)) throw new WorkspaceError(`Unknown role "${r}" in ${fe.id}`);
    }
    datasets.set(fe.id, {
      id: fe.id,
      name: fe.name,
      origin: fe.origin,
      ...(fe.importRecord ? { importRecord: fe.importRecord } : {}),
      ...(fe.needsFixing ? { needsFixing: fe.needsFixing } : {}),
      ...(fe.fixedBy ? { fixedBy: fe.fixedBy } : {}),
      versions,
      activeVersion: fe.activeVersion,
      roles: fe.roles,
      lineage: fe.lineage,
    });
  }
  for (const id of file.order) if (!datasets.has(id)) throw new WorkspaceError(`order lists unknown dataset ${id}`);
  return { datasets, order: [...file.order] };
}

/** Convenience: workspace (+ other project content) → .spinoml ZIP bytes. */
export async function saveWorkspaceProject(
  ws: Workspace,
  args: { name: string; versions?: "all" | "active"; createdAt?: string } & Omit<
    Parameters<typeof buildProject>[0],
    "name" | "datasets" | "workspace" | "createdAt"
  >,
): Promise<Uint8Array> {
  const parts = workspaceToProjectParts(ws, { versions: args.versions ?? "all" });
  const { zipBytes } = await buildProject({
    name: args.name,
    datasets: parts.datasets,
    workspace: parts.workspace,
    ...(args.pipelines ? { pipelines: args.pipelines } : {}),
    ...(args.models ? { models: args.models } : {}),
    ...(args.extras ? { extras: args.extras } : {}),
    ...(args.createdAt ? { createdAt: args.createdAt } : {}),
  });
  return zipBytes;
}

export async function loadWorkspaceProject(bytes: Uint8Array, fileName = "project.spinoml"): Promise<{ workspace: Workspace; project: SpinomlProject }> {
  const project = await parseProject(bytes, fileName);
  return { workspace: workspaceFromProject(project), project };
}
