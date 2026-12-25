/**
 * Project ZIP `.spinoml` (F-24).
 * Contains manifest.json + payloads with SHA-256 digests for every listed file.
 * Import refuses missing digest, digest mismatch, unknown major version,
 * pickle names, and executable content.
 */

import { fingerprintDataset } from "../dataset/canonical";
import type { CanonicalDataset } from "../dataset/types";
import type { SpinomlModelFile } from "../models/bundle";
import { sha256Hex, serializeModelFile, parseModelFile } from "../models/bundle";
import {
  buildPipeline,
  parsePipeline,
  serializePipeline,
  type SpinomlPipeline,
  PIPELINE_SCHEMA_VERSION,
} from "./pipeline";
import { isZipBytes, unzipStore, zipStore } from "./zip";

export const PROJECT_FORMAT_VERSION = "1.0.0" as const;

export interface ProjectManifestFile {
  path: string;
  sha256: string;
  role: "dataset" | "pipeline" | "script" | "model" | "experiment" | "visualization" | "workspace" | "other";
}

export interface ProjectManifest {
  kind: "spinoml-project";
  projectFormatVersion: typeof PROJECT_FORMAT_VERSION;
  name: string;
  createdAt: string;
  files: ProjectManifestFile[];
}

export interface SpinomlProject {
  manifest: ProjectManifest;
  datasets: Record<string, CanonicalDataset>;
  pipelines: Record<string, SpinomlPipeline>;
  models: Record<string, SpinomlModelFile>;
  /** Extra UTF-8 text payloads (experiments, viz configs) keyed by path. */
  extras: Record<string, string>;
  /** workspace.json text (datasets' roles, versions, lineage, import settings), if present. */
  workspace: string | null;
  /** Preprocessing scripts (schema 2.0.0 JSON text, src/pipeline/serialize.ts) by id. */
  scripts: Record<string, string>;
}

// Re-export pickle refusal for project filenames
function assertNoPickleName(name: string): void {
  const lower = name.toLowerCase();
  if (
    lower.endsWith(".pkl") ||
    lower.endsWith(".pickle") ||
    lower.endsWith(".joblib") ||
    lower.endsWith(".skops") ||
    lower.includes("cloudpickle")
  ) {
    throw new Error(
      "Pickle-based files are refused (F-24/F-25). Use a native .spinoml project or model.",
    );
  }
}

function major(version: string): number {
  const m = /^(\d+)/.exec(version);
  if (!m) throw new Error(`Invalid projectFormatVersion: ${version}`);
  return Number(m[1]);
}

function datasetToJson(ds: CanonicalDataset): string {
  // Deterministic serialization for digest
  const payload = {
    id: ds.id,
    version: ds.version,
    fingerprint: ds.fingerprint,
    parentFingerprint: ds.parentFingerprint,
    rowIds: ds.rowIds,
    rowProvenance: ds.rowProvenance ?? null,
    columns: ds.columns.map((c) => ({
      meta: c.meta,
      valid: c.valid,
      values: c.values.map((v) => (typeof v === "bigint" ? v.toString() : v)),
    })),
  };
  return `${JSON.stringify(payload)}\n`;
}

async function datasetFromJson(text: string): Promise<CanonicalDataset> {
  const obj = JSON.parse(text) as {
    id: string;
    version: number;
    fingerprint: string;
    parentFingerprint: string | null;
    rowIds: string[];
    rowProvenance?: string[] | null;
    columns: CanonicalDataset["columns"];
  };
  // Restore bigints for Integer columns
  const columns = obj.columns.map((c) => {
    if (c.meta.storedType === "Integer") {
      return {
        ...c,
        values: (c.values as unknown[]).map((v) =>
          typeof v === "bigint" ? v : BigInt(String(v)),
        ) as bigint[],
      };
    }
    return c;
  });
  const base: Omit<CanonicalDataset, "fingerprint"> = {
    id: obj.id,
    version: obj.version,
    parentFingerprint: obj.parentFingerprint,
    rowIds: obj.rowIds,
    columns,
  };
  if (obj.rowProvenance) base.rowProvenance = obj.rowProvenance;
  const fp = await fingerprintDataset(base);
  if (obj.fingerprint && obj.fingerprint !== fp) {
    throw new Error(
      `Dataset fingerprint mismatch for ${obj.id} — refusing tamper (F-24/F-27)`,
    );
  }
  return { ...base, fingerprint: fp };
}

export async function buildProject(input: {
  name: string;
  datasets?: Record<string, CanonicalDataset>;
  pipelines?: Record<string, SpinomlPipeline>;
  models?: Record<string, SpinomlModelFile>;
  extras?: Record<string, string>;
  /** workspace.json text (src/workspace/serialize.ts). */
  workspace?: string;
  /** Script JSON texts by id (stored under scripts/<id>.json). */
  scripts?: Record<string, string>;
  createdAt?: string;
}): Promise<{ project: SpinomlProject; zipBytes: Uint8Array }> {
  const datasets = input.datasets ?? {};
  const pipelines = input.pipelines ?? {};
  const models = input.models ?? {};
  const extras = input.extras ?? {};
  const files: ProjectManifestFile[] = [];
  const entries: { path: string; data: Uint8Array }[] = [];
  const enc = new TextEncoder();

  for (const [key, ds] of Object.entries(datasets)) {
    const path = `datasets/${key}.json`;
    const text = datasetToJson(ds);
    const sha256 = await sha256Hex(text);
    files.push({ path, sha256, role: "dataset" });
    entries.push({ path, data: enc.encode(text) });
  }
  for (const [key, pipe] of Object.entries(pipelines)) {
    const path = `pipelines/${key}.json`;
    const text = serializePipeline(pipe);
    const sha256 = await sha256Hex(text);
    files.push({ path, sha256, role: "pipeline" });
    entries.push({ path, data: enc.encode(text) });
  }
  for (const [key, model] of Object.entries(models)) {
    const path = `models/${key}.spinoml.json`;
    const text = serializeModelFile(model);
    const sha256 = await sha256Hex(text);
    files.push({ path, sha256, role: "model" });
    entries.push({ path, data: enc.encode(text) });
  }
  for (const [path, text] of Object.entries(extras)) {
    if (!path.startsWith("experiments/") && !path.startsWith("visualizations/")) {
      throw new Error(`Extra path must be under experiments/ or visualizations/: ${path}`);
    }
    const sha256 = await sha256Hex(text);
    const role = path.startsWith("experiments/") ? "experiment" : "visualization";
    files.push({ path, sha256, role });
    entries.push({ path, data: enc.encode(text) });
  }

  for (const [id, text] of Object.entries(input.scripts ?? {})) {
    if (!/^[A-Za-z0-9_.-]+$/.test(id)) throw new Error(`Script id "${id}" cannot be used in a file name`);
    const path = `scripts/${id}.json`;
    const sha256 = await sha256Hex(text);
    files.push({ path, sha256, role: "script" });
    entries.push({ path, data: enc.encode(text) });
  }
  if (input.workspace !== undefined) {
    const path = "workspace.json";
    const sha256 = await sha256Hex(input.workspace);
    files.push({ path, sha256, role: "workspace" });
    entries.push({ path, data: enc.encode(input.workspace) });
  }

  const manifest: ProjectManifest = {
    kind: "spinoml-project",
    projectFormatVersion: PROJECT_FORMAT_VERSION,
    name: input.name,
    createdAt: input.createdAt ?? new Date().toISOString(),
    files,
  };
  const manifestText = `${JSON.stringify(manifest, null, 2)}\n`;
  entries.unshift({ path: "manifest.json", data: enc.encode(manifestText) });

  const zipBytes = zipStore(entries);
  return {
    project: { manifest, datasets, pipelines, models, extras, workspace: input.workspace ?? null, scripts: input.scripts ?? {} },
    zipBytes,
  };
}

export async function parseProject(
  bytes: Uint8Array,
  fileName = "project.spinoml",
): Promise<SpinomlProject> {
  assertNoPickleName(fileName);
  if (!isZipBytes(bytes)) {
    throw new Error(
      "Not a SpinoML project ZIP (F-24). Model JSON .spinoml uses parseModelFile.",
    );
  }
  const entries = unzipStore(bytes);
  const map = new Map(entries.map((e) => [e.path, e.data]));
  const manifestBytes = map.get("manifest.json");
  if (!manifestBytes) {
    throw new Error("Project ZIP missing manifest.json (F-24)");
  }
  const dec = new TextDecoder();
  const manifest = JSON.parse(dec.decode(manifestBytes)) as ProjectManifest;
  if (manifest.kind !== "spinoml-project") {
    throw new Error('manifest.kind must be "spinoml-project"');
  }
  if (major(manifest.projectFormatVersion) !== major(PROJECT_FORMAT_VERSION)) {
    throw new Error(
      `Unsupported projectFormatVersion ${manifest.projectFormatVersion} (F-24)`,
    );
  }
  if (!Array.isArray(manifest.files)) {
    throw new Error("manifest.files missing");
  }

  const datasets: Record<string, CanonicalDataset> = {};
  const pipelines: Record<string, SpinomlPipeline> = {};
  const models: Record<string, SpinomlModelFile> = {};
  const extras: Record<string, string> = {};
  let workspace: string | null = null;
  const scripts: Record<string, string> = {};

  for (const f of manifest.files) {
    const data = map.get(f.path);
    if (!data) {
      throw new Error(`Manifest lists missing file: ${f.path}`);
    }
    const text = dec.decode(data);
    const dig = await sha256Hex(text);
    if (!f.sha256) {
      throw new Error(`Missing SHA-256 digest for ${f.path} (F-24)`);
    }
    if (dig !== f.sha256) {
      throw new Error(
        `SHA-256 mismatch for ${f.path} — refusing tampered project (F-24)`,
      );
    }
    if (f.role === "dataset") {
      const key = f.path.replace(/^datasets\//, "").replace(/\.json$/, "");
      datasets[key] = await datasetFromJson(text);
    } else if (f.role === "pipeline") {
      const key = f.path.replace(/^pipelines\//, "").replace(/\.json$/, "");
      pipelines[key] = parsePipeline(JSON.parse(text));
    } else if (f.role === "model") {
      const key = f.path
        .replace(/^models\//, "")
        .replace(/\.spinoml\.json$/, "")
        .replace(/\.json$/, "");
      models[key] = await parseModelFile(text, `${key}.spinoml`);
    } else if (f.role === "workspace") {
      workspace = text;
    } else if (f.role === "script") {
      scripts[f.path.replace(/^scripts\//, "").replace(/\.json$/, "")] = text;
    } else {
      extras[f.path] = text;
    }
  }

  return { manifest, datasets, pipelines, models, extras, workspace, scripts };
}

export { buildPipeline, parsePipeline, serializePipeline, PIPELINE_SCHEMA_VERSION };
export type { SpinomlPipeline };

/** Sniff project ZIP vs model JSON vs pickle name. */
export async function openSpinomlBytes(
  bytes: Uint8Array,
  fileName: string,
): Promise<
  | { kind: "project"; project: SpinomlProject }
  | { kind: "model"; model: SpinomlModelFile }
> {
  assertNoPickleName(fileName);
  if (isZipBytes(bytes)) {
    return { kind: "project", project: await parseProject(bytes, fileName) };
  }
  const text = new TextDecoder().decode(bytes);
  const model = await parseModelFile(text, fileName);
  return { kind: "model", model };
}
