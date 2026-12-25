/**
 * One archive format for every element download (Plan MVP Improvement §2.4): an element and the
 * elements it references. A ZIP:
 *
 *   spinoml-archive.json                         manifest: format, version, contents, entries in order
 *   data/datasets/0001-sales.csv/element.json    one folder per element: its description (with a uid)…
 *   data/datasets/0001-sales.csv/slot-dataset.json  …one file per stored content (lossless JSON)…
 *   data/datasets/0001-sales.csv/sales.csv       …and readable copies (CSV, PNG), never read back
 *   session/…                                    other files (a session's settings, defaults, state)
 *
 * Order: the manifest's, else the 4-digit prefix (an archive zipped again by hand keeps it).
 * References between elements use each element's uid, so renamed folders still import.
 * Folder names are for people; a ZIP put inside another folder before zipping still imports.
 */
import { unzip, zipStore, type ZipEntry } from "../project/zip";
import { CATEGORY_OF_TYPE, ELEMENT_TYPES, type ElementType } from "../registry/formats";
import { APP_VERSION } from "../engine/types";
import { decode, encode } from "./codec";

export const ARCHIVE_FORMAT = "spinoml-archive";
export const ARCHIVE_VERSION = "1.0.0";
export const ELEMENT_FORMAT = "spinoml-history-element";
export const MANIFEST_NAME = "spinoml-archive.json";
/** Shown wherever a ZIP is downloaded. */
export const ARCHIVE_NOTICE = "Please do not change the folder structure inside this ZIP: SpinoML uses it to recognize each element when you import it again.";

/** Folder of each type, under its category's folder. */
export const TYPE_FOLDER: Record<ElementType, string> = {
  dataset: "datasets",
  script: "scripts",
  fixScript: "fix-scripts",
  scriptRun: "script-runs",
  model: "models",
  trainingConfig: "training-configs",
  training: "training-results",
  trainingRun: "trainings",
  predictionConfig: "prediction-configs",
  prediction: "prediction-runs",
  predictionOutputs: "prediction-outputs",
  performanceReport: "performance-reports",
  plot: "plots",
  visualization: "plots-with-data",
};

/** What an archive holds about one element (the same fields as a session record, plus its contents). */
export interface ArchiveElement {
  /** Unique id inside the archive; `refs` point to these. */
  uid: string;
  type: ElementType;
  title: string;
  name?: string;
  createdAt: string;
  status?: string;
  facts: Array<{ label: string; value: string }>;
  source: { page: string; datasetName: string | null; datasetFingerprint: string | null };
  how: "auto" | "manual" | "import";
  origin?: "import" | "script" | "fix";
  refs?: Record<string, string[]>;
  slots: Record<string, unknown>;
}

export interface ArchiveManifest {
  format: typeof ARCHIVE_FORMAT;
  formatVersion: string;
  appVersion: string;
  createdAt: string;
  /** What the archive was made for: "history", "session", "defaults"… (informative). */
  contents: string[];
  entries: Array<{ uid: string; type: ElementType; folder: string }>;
}

export interface ArchiveContents {
  manifest: ArchiveManifest | null;
  /** In order: the manifest's, else the folders' 4-digit prefixes. */
  elements: ArchiveElement[];
  /** Every other file (relative to the archive's root): session state, settings, defaults. */
  files: ZipEntry[];
}

/** A readable copy written next to an element's contents (never read back). */
export interface ReadableFile {
  name: string;
  data: Uint8Array | string;
}

const enc = new TextEncoder();
const bytesOf = (d: Uint8Array | string) => (typeof d === "string" ? enc.encode(d) : d);

/** A file or folder name people can read, without characters other systems refuse. */
export function slug(name: string): string {
  const s = name
    .normalize("NFC")
    .replace(/[\\/:*?"<>|#%&{}$!'@`=+^~\u0000-\u001f]/g, " ")
    .replace(/\.{2,}/g, ".")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 80)
    .replace(/[. ]+$/, "");
  return s || "element";
}

const pad = (i: number, width: number) => String(i).padStart(width, "0");

/**
 * Write elements (oldest first) and other files into one ZIP.
 * `readable(element)` may add human-readable copies (a dataset's CSV, a plot's PNG).
 */
export function writeArchive(
  elements: readonly ArchiveElement[],
  options: { contents: string[]; files?: ZipEntry[]; readable?: (e: ArchiveElement) => ReadableFile[]; createdAt?: string },
): Uint8Array {
  const ordered = [...elements].sort((a, b) => (a.createdAt < b.createdAt ? -1 : a.createdAt > b.createdAt ? 1 : 0));
  const width = Math.max(4, String(ordered.length).length);
  const uids = new Set<string>();
  const entries: ZipEntry[] = [];
  const manifest: ArchiveManifest = {
    format: ARCHIVE_FORMAT,
    formatVersion: ARCHIVE_VERSION,
    appVersion: APP_VERSION,
    createdAt: options.createdAt ?? new Date().toISOString(),
    contents: options.contents,
    entries: [],
  };
  ordered.forEach((e, i) => {
    if (uids.has(e.uid)) throw new Error(`Two elements share the id ${e.uid}.`);
    uids.add(e.uid);
    const folder = `${CATEGORY_OF_TYPE[e.type]}/${TYPE_FOLDER[e.type]}/${pad(i + 1, width)}-${slug(e.name ?? e.title)}`;
    const slotFiles: Record<string, string> = {};
    for (const [k, v] of Object.entries(e.slots)) {
      const file = `slot-${slug(k)}.json`;
      slotFiles[k] = file;
      entries.push({ path: `${folder}/${file}`, data: enc.encode(encode(v)) });
    }
    const { slots: _s, ...meta } = e;
    entries.push({ path: `${folder}/element.json`, data: enc.encode(`${encode({ format: ELEMENT_FORMAT, formatVersion: ARCHIVE_VERSION, ...meta, slotFiles }, true)}\n`) });
    for (const r of options.readable?.(e) ?? []) entries.push({ path: `${folder}/${slug(r.name)}`, data: bytesOf(r.data) });
    manifest.entries.push({ uid: e.uid, type: e.type, folder });
  });
  for (const f of options.files ?? []) entries.push(f);
  entries.unshift({ path: MANIFEST_NAME, data: enc.encode(`${JSON.stringify(manifest, null, 1)}\n`) });
  for (const e of entries) if (e.path.includes("..") || e.path.startsWith("/")) throw new Error(`Illegal archive path: ${e.path}`);
  return zipStore(entries);
}

export class ArchiveError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ArchiveError";
  }
}

const prefixOf = (folder: string): number => {
  const m = /^(\d+)-/.exec(folder.split("/").pop() ?? "");
  return m ? Number(m[1]) : Number.MAX_SAFE_INTEGER;
};

/** Read an archive made by `writeArchive`, also after it was unzipped and zipped again by hand. */
export async function readArchive(bytes: Uint8Array): Promise<ArchiveContents> {
  const all = await unzip(bytes);
  const dec = new TextDecoder();
  // The archive's root: where the manifest is; else the common folder of the element files.
  const manifestEntry = all.find((e) => e.path === MANIFEST_NAME || e.path.endsWith(`/${MANIFEST_NAME}`));
  const elementFiles = all.filter((e) => e.path === "element.json" || e.path.endsWith("/element.json"));
  let root = "";
  if (manifestEntry) root = manifestEntry.path.slice(0, manifestEntry.path.length - MANIFEST_NAME.length);
  else if (elementFiles.length) {
    const firsts = new Set(elementFiles.map((e) => e.path.split("/")[0]));
    const knownCategory = (s: string | undefined) => !!s && ["data", "train", "predict", "visualize"].includes(s);
    if (firsts.size === 1 && !knownCategory([...firsts][0])) root = `${[...firsts][0]}/`;
  }
  const rel = (p: string) => (p.startsWith(root) ? p.slice(root.length) : p);
  const byPath = new Map(all.map((e) => [rel(e.path), e]));

  let manifest: ArchiveManifest | null = null;
  if (manifestEntry) {
    try {
      const m = JSON.parse(dec.decode(manifestEntry.data)) as ArchiveManifest;
      if (m.format === ARCHIVE_FORMAT) manifest = m;
    } catch {
      manifest = null;
    }
  }

  const found: Array<{ folder: string; element: ArchiveElement }> = [];
  const used = new Set<string>();
  if (manifestEntry) used.add(rel(manifestEntry.path));
  for (const ef of elementFiles) {
    const path = rel(ef.path);
    const folder = path.slice(0, Math.max(0, path.length - "/element.json".length));
    let meta: Record<string, unknown>;
    try {
      meta = decode<Record<string, unknown>>(dec.decode(ef.data));
    } catch {
      throw new ArchiveError(`${path} is not valid JSON: the archive was changed or damaged.`);
    }
    if (meta.format !== ELEMENT_FORMAT) continue;
    const type = meta.type as ElementType;
    if (!ELEMENT_TYPES.includes(type)) throw new ArchiveError(`${path}: unknown element type "${String(meta.type)}" (made by a newer SpinoML?).`);
    const slotFiles = (meta.slotFiles ?? {}) as Record<string, string>;
    const slots: Record<string, unknown> = {};
    for (const [slot, file] of Object.entries(slotFiles)) {
      const p = folder ? `${folder}/${file}` : file;
      const entry = byPath.get(p);
      if (!entry) throw new ArchiveError(`${p} is missing: the folder of "${String(meta.name ?? meta.title)}" was changed.`);
      used.add(p);
      slots[slot] = decode(dec.decode(entry.data));
    }
    used.add(path);
    const { format: _f, formatVersion: _v, slotFiles: _sf, ...rest } = meta;
    found.push({ folder, element: { ...(rest as unknown as Omit<ArchiveElement, "slots">), slots } });
  }

  // Order: manifest, then folder prefix, then date.
  const rank = new Map(manifest?.entries.map((e, i) => [e.uid, i]) ?? []);
  found.sort((a, b) => {
    const ra = rank.get(a.element.uid) ?? Number.MAX_SAFE_INTEGER;
    const rb = rank.get(b.element.uid) ?? Number.MAX_SAFE_INTEGER;
    if (ra !== rb) return ra - rb;
    const pa = prefixOf(a.folder);
    const pb = prefixOf(b.folder);
    if (pa !== pb) return pa - pb;
    return a.element.createdAt < b.element.createdAt ? -1 : a.element.createdAt > b.element.createdAt ? 1 : 0;
  });

  // Files of element folders that were not read are readable copies: not "other files".
  const elementFolders = found.map((f) => `${f.folder}/`);
  const files = all
    .map((e) => ({ path: rel(e.path), data: e.data }))
    .filter((e) => e.path && !used.has(e.path) && !elementFolders.some((f) => e.path.startsWith(f)));
  return { manifest, elements: found.map((f) => f.element), files };
}
