/**
 * Import page state (UI plan U6), in the store so leaving the page never loses the work.
 * - One entry per chosen file (multi-file import, audit 2.12); the page edits the current one.
 *   The editor values (`draft`, `typeOverrides`, …) are computed views of the current entry.
 * - Every file is scanned as soon as it is chosen, and again after each option change (debounced).
 *   A generation number per file keeps a late result from replacing a newer one.
 * - Automatic import (Plan MVP Improvement §2.7): a successful scan imports the dataset into the
 *   session at once, and saves it to the session; a later change of the settings updates the same
 *   dataset (same id) and replaces its session element (one entry per file). A file whose name is
 *   already in the session asks first: add a number, replace that dataset, or cancel.
 * - Large files (2.13): an immediate preview from the first part of the file, and the full read
 *   in the background worker with its stage shown; adding to the session waits for the full read.
 * - Remembered settings (2.11): reapplied only to a file with the identical header, lossy choices
 *   switched off and listed for re-confirmation.
 */
import { TUTORIAL_CSV } from "../../../distribution/embedded";
import { computed, signal } from "@preact/signals";
import { readBytes } from "../../download";
import { workspace, adoptWorkspace, lastImportFileName } from "../../store/workspace";
import { addImportedDataset, replaceImported, setFixState, type Workspace } from "../../../workspace/workspace";
import { textDataset } from "../../../preprocessing/fix/raw-dataset";
import { addRecord, deleteRecord } from "../../../registry/store";
import { createDataset } from "../../../dataset/canonical";
import type { CanonicalDataset } from "../../../dataset/types";
import { submit, EngineUnavailableError } from "../../jobs";
import {
  applyColumnChoices,
  DEFAULT_NUMERIC_CHOICES,
  defaultDraftSettings,
  headBytes,
  isBreaking,
  rawTableOfScan,
  runImport,
  TUTORIAL_FILE_NAME,
  sha256OfBytes,
  uniqueDatasetId,
  type ColumnChoice,
  type ImportDraftSettings,
  type ImportOutcome,
  type NumericChoices,
  type NumericRule,
  type TypeOverride,
} from "./run-import";
import { describeRemembered, remember, rememberedImports, sameHeader, toRemembered, type RememberedImport } from "./memory";

/** Files above this size are read in the background worker, with a preview first. */
export const LARGE_FILE_BYTES = 4 * 1024 * 1024;

export interface ReapplyReport {
  status: "applied" | "header-changed";
  items: string[];
  /** Lossy choices of the remembered settings, switched off until confirmed again. */
  reconfirm: RememberedImport["lossy"];
}

export interface FileDraft {
  key: number;
  name: string;
  bytes: Uint8Array;
  draft: ImportDraftSettings;
  overrides: Record<string, TypeOverride>;
  choices: Record<string, ColumnChoice>;
  numeric: NumericChoices;
  outcome: ImportOutcome | null;
  scanning: boolean;
  stage: string | null;
  error: string | null;
  committedId: string | null;
  reapplied: ReapplyReport | null;
  /** The session dataset this file replaces ("Replace existing file and continue"). */
  replaceId: string | null;
  /** This file's dataset in the session (replaced by each update: one entry per file). */
  registryId: string | null;
  /** How many times this file was imported into the session (0: not yet; 2+: updated). */
  imports: number;
  /** Scans that failed in a row (the message changes from the second one). */
  failures: number;
}

export const files = signal<FileDraft[]>([]);
export const currentKey = signal<number | null>(null);
/** A chosen file whose name is already in the session: the dialog's question (resolved by its answer). */
export const nameConflict = signal<{ name: string; answer(choice: "number" | "replace" | "cancel"): void } | null>(null);
export const lastCommitted = signal<{ id: string; name: string; dataset: CanonicalDataset; warnings: string[]; likelyIds: string[] } | null>(null);

const cur = computed(() => files.value.find((f) => f.key === currentKey.value) ?? null);
export const importFile = computed(() => (cur.value ? { name: cur.value.name, bytes: cur.value.bytes } : null));
export const currentFile = cur;
export const draft = computed(() => cur.value?.draft ?? defaultDraftSettings());
export const typeOverrides = computed(() => cur.value?.overrides ?? {});
export const columnChoices = computed(() => cur.value?.choices ?? {});
export const numericChoices = computed(() => cur.value?.numeric ?? DEFAULT_NUMERIC_CHOICES);
export const outcome = computed(() => cur.value?.outcome ?? null);
export const scanning = computed(() => cur.value?.scanning ?? false);
export const scanError = computed(() => cur.value?.error ?? null);

let nextKey = 1;
const generation = new Map<number, number>();

function entry(key: number): FileDraft | undefined {
  return files.value.find((f) => f.key === key);
}

function update(key: number, patch: Partial<FileDraft>): void {
  files.value = files.value.map((f) => (f.key === key ? { ...f, ...patch } : f));
}

function freshEntry(name: string, bytes: Uint8Array): FileDraft {
  return { key: nextKey++, name, bytes, draft: defaultDraftSettings(), overrides: {}, choices: {}, numeric: DEFAULT_NUMERIC_CHOICES, outcome: null, scanning: false, stage: null, error: null, committedId: null, reapplied: null, replaceId: null, registryId: null, imports: 0, failures: 0 };
}

/** The id of this file's dataset: the one it updates or replaces, else a new one. */
function idFor(f: FileDraft): string {
  const keep = f.committedId ?? f.replaceId;
  if (keep && workspace.value.datasets.has(keep)) return keep;
  return uniqueDatasetId(workspace.value, f.name);
}

async function fullImport(f: FileDraft, onStage: (s: string) => void): Promise<ImportOutcome> {
  const args = { bytes: f.bytes, draft: f.draft, overrides: f.overrides, datasetId: idFor(f), numeric: f.numeric };
  if (f.bytes.length >= LARGE_FILE_BYTES && typeof Worker !== "undefined") {
    try {
      const job = submit<ImportOutcome>("import.run", args, { label: `Import ${f.name}`, origin: "/import" });
      const stop = job.progress.subscribe((p) => p?.label && onStage(p.label));
      try {
        return await job.result;
      } finally {
        stop();
      }
    } catch (err) {
      if (!(err instanceof EngineUnavailableError)) throw err;
      // No worker available: read it here.
    }
  }
  return runImport(args.bytes, args.draft, args.overrides, args.datasetId, args.numeric, (s) => onStage(s));
}

/** Scan one file with its own settings. */
export async function scanEntry(key: number): Promise<void> {
  const f0 = entry(key);
  if (!f0) return;
  const gen = (generation.get(key) ?? 0) + 1;
  generation.set(key, gen);
  const live = () => generation.get(key) === gen;
  update(key, { scanning: true, error: null, stage: null });
  try {
    // Large file: a preview from its first part right away.
    const head = f0.bytes.length >= LARGE_FILE_BYTES ? headBytes(f0.bytes) : null;
    if (head) {
      const pv = await runImport(head, f0.draft, f0.overrides, idFor(f0), f0.numeric);
      if (!live()) return;
      if (pv.base.ok) update(key, { outcome: { ...pv, partial: { rows: pv.base.scan.rowCount } } });
    }
    const out = await fullImport(entry(key) ?? f0, (s) => live() && update(key, { stage: s }));
    if (!live()) return;
    update(key, { outcome: out, ...(out.dropped.length ? { overrides: out.kept } : {}) });
    const ok = out.base.ok && !!out.final?.ok;
    update(key, { failures: ok ? 0 : (entry(key)?.failures ?? 0) + 1 });
    // A successful scan imports the dataset (or updates it) at once. A file whose fields could be
    // read but not typed is imported too, marked "Needs fixing" (Fix Dataset repairs it).
    if (ok) {
      update(key, { scanning: false, stage: null });
      await autoImport(key);
    } else if (breaking(out)) {
      update(key, { scanning: false, stage: null });
      await autoImport(key, true);
    }
  } catch (err) {
    if (live()) update(key, { error: (err as Error).message, failures: (entry(key)?.failures ?? 0) + 1 });
  } finally {
    if (live()) update(key, { scanning: false, stage: null });
  }
}

/** First scan of a new file: remembered settings for this file name, if the header is identical. */
async function firstScan(key: number): Promise<void> {
  const f = entry(key);
  if (!f) return;
  const rec = rememberedImports.value[f.name];
  if (rec) {
    update(key, { draft: rec.draft, overrides: rec.overrides, choices: rec.choices, numeric: rec.numeric });
    await scanEntry(key);
    const after = entry(key);
    const header = after?.outcome?.base.ok ? after.outcome.base.scan.columnNames : null;
    if (header && sameHeader(header, rec.header)) {
      update(key, { reapplied: { status: "applied", items: describeRemembered(rec), reconfirm: rec.lossy } });
      return;
    }
    // Structure changed: back to automatic detection, and say why.
    update(key, { draft: defaultDraftSettings(), overrides: {}, choices: {}, numeric: DEFAULT_NUMERIC_CHOICES, reapplied: { status: "header-changed", items: [], reconfirm: [] } });
  }
  await scanEntry(key);
}

import { numberedFileName } from "../../../app-core/names";
export { numberedFileName };

const sessionNames = () => new Set([...workspace.value.datasets.values()].map((e) => e.name));

function ask(name: string): Promise<"number" | "replace" | "cancel"> {
  return new Promise((resolve) => {
    nameConflict.value = {
      name,
      answer: (c) => {
        nameConflict.value = null;
        resolve(c);
      },
    };
  });
}

export async function selectFiles(list: File[]): Promise<void> {
  const added: FileDraft[] = [];
  for (const file of list) {
    const f = freshEntry(file.name, await readBytes(file));
    // A file with the same name is already in the session: the user decides first.
    const clash = [...workspace.value.datasets.values()].find((e) => e.name === f.name);
    if (clash) {
      const c = await ask(f.name);
      if (c === "cancel") continue;
      if (c === "number") f.name = numberedFileName(f.name, new Set([...sessionNames(), ...added.map((a) => a.name)]));
      else f.replaceId = clash.id;
    }
    added.push(f);
  }
  if (!added.length) return;
  // Files already added to the session leave the list when new ones are chosen.
  files.value = [...files.value.filter((f) => f.committedId === null), ...added];
  currentKey.value = added[0]!.key;
  lastImportFileName.value = added[0]!.name;
  lastCommitted.value = null;
  for (const f of added) await firstScan(f.key);
}

export async function selectFile(file: File): Promise<void> {
  await selectFiles([file]);
}

export function switchFile(key: number): void {
  if (entry(key)) currentKey.value = key;
}

export async function scanNow(): Promise<void> {
  if (currentKey.value !== null) await scanEntry(currentKey.value);
}

export function resetImport(): void {
  for (const k of generation.keys()) generation.set(k, (generation.get(k) ?? 0) + 1);
  files.value = [];
  currentKey.value = null;
  lastCommitted.value = null;
}

let timer: ReturnType<typeof setTimeout> | null = null;

/** Re-scan the current file shortly after an option change (several quick changes → one scan). */
export function scheduleScan(delayMs = 250): void {
  const key = currentKey.value;
  if (key === null) return;
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => {
    timer = null;
    void scanEntry(key);
  }, delayMs);
}

function patchCurrent(patch: Partial<FileDraft>): void {
  if (currentKey.value !== null) update(currentKey.value, patch);
}

export function setDraft(patch: Partial<ImportDraftSettings>): void {
  patchCurrent({ draft: { ...draft.value, ...patch } });
  scheduleScan();
}

/** Type override for a column (null or the inferred type removes it). */
export function setTypeOverride(name: string, type: TypeOverride["type"] | null, inferred: TypeOverride["type"], convertFailuresToMissing = false): void {
  const next = { ...typeOverrides.value };
  if (type === null || (type === inferred && !convertFailuresToMissing)) delete next[name];
  else next[name] = { type, baseType: inferred, convertFailuresToMissing };
  patchCurrent({ overrides: next });
  scheduleScan(0);
}

/** Rename a column (columns are removed in Preprocessing, never here): the session's dataset follows. */
export function setColumnChoice(name: string, patch: Partial<ColumnChoice>): void {
  const c = columnChoices.value[name] ?? { include: true, rename: name };
  patchCurrent({ choices: { ...columnChoices.value, [name]: { ...c, ...patch, include: true } } });
  const key = currentKey.value;
  if (key !== null && entry(key)?.committedId) void autoImport(key);
}

/** Numeric policy: column null = the global default; value null = back to the default for that column. */
export function setNumericRule(column: string | null, key: keyof NumericRule, value: boolean | null): void {
  const n = numericChoices.value;
  if (column === null) patchCurrent({ numeric: { ...n, global: { ...n.global, [key]: value ?? false } } });
  else {
    const own = { ...n.columns[column] };
    if (value === null) delete own[key];
    else own[key] = value;
    const columns = { ...n.columns, [column]: own };
    if (!Object.keys(own).length) delete columns[column];
    patchCurrent({ numeric: { ...n, columns } });
  }
  scheduleScan(0);
}

/** Confirm again one lossy choice of the remembered settings (with the count now shown). */
export function reconfirm(item: RememberedImport["lossy"][number]): void {
  const f = cur.value;
  if (!f) return;
  if (item.kind === "convert") {
    const o = f.overrides[item.column];
    if (o) setTypeOverride(item.column, o.type, o.baseType, true);
  } else setNumericRule(item.column, item.kind, true);
  const r = cur.value?.reapplied;
  if (r) patchCurrent({ reapplied: { ...r, reconfirm: r.reconfirm.filter((x) => x !== item) } });
}

/** Header of a scanned file (null while unscanned or unreadable). */
export function headerOf(f: FileDraft): string[] | null {
  return f.outcome?.base.ok ? f.outcome.base.scan.columnNames : null;
}

/** Copy the current file's settings to every other file with the identical header (2.12); lossy choices are not copied. */
export async function applyToSameHeader(): Promise<{ applied: string[]; different: string[] }> {
  const src = cur.value;
  const header = src ? headerOf(src) : null;
  if (!src || !header) return { applied: [], different: [] };
  const rec = toRemembered(src.name, header, src.draft, src.overrides, src.choices, src.numeric);
  const applied: string[] = [];
  const different: string[] = [];
  for (const f of files.value) {
    if (f.key === src.key) continue;
    const h = headerOf(f);
    if (h && sameHeader(h, header)) {
      update(f.key, { draft: rec.draft, overrides: rec.overrides, choices: rec.choices, numeric: rec.numeric, reapplied: { status: "applied", items: describeRemembered(rec), reconfirm: rec.lossy } });
      applied.push(f.name);
    } else different.push(f.name);
  }
  for (const f of files.value) if (applied.includes(f.name)) await scanEntry(f.key);
  return { applied, different };
}

export function isReady(f: FileDraft): boolean {
  return !!f.outcome && !f.outcome.partial && f.outcome.base.ok && !!f.outcome.final?.ok && !f.scanning;
}

/** The scanned file's dataset, under the id it keeps in the session. */
async function datasetOf(f: FileDraft, ws: Workspace, id: string): Promise<CanonicalDataset> {
  const out = f.outcome!;
  if (!out.base.ok || !out.final?.ok) throw new Error(`${f.name}: nothing to import yet.`);
  let ds = await applyColumnChoices(out.final.dataset, f.choices);
  const prev = ws.datasets.get(id);
  // An update after Preprocessing made versions: the new content is the next version.
  const version = prev && prev.versions.length > 1 ? Math.max(...prev.versions.map((v) => v.version)) + 1 : 1;
  if (ds.id !== id || ds.version !== version) ds = await createDataset({ id, columns: ds.columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version });
  return ds;
}

/** The import record kept with the dataset (re-imports the same bytes identically). */
async function recordOf(f: FileDraft) {
  const out = f.outcome!;
  if (!out.base.ok) throw new Error(`${f.name}: nothing to import yet.`);
  return { settings: out.base.resolved, detections: out.base.detections, source: { fileName: f.name, byteLength: f.bytes.length, sha256: await sha256OfBytes(f.bytes) } };
}

/** Into the workspace: a new dataset, or the update of the one this file imported (or replaces). */
async function commitEntry(f: FileDraft, ws: Workspace): Promise<{ ws: Workspace; id: string; dataset: CanonicalDataset }> {
  const out = f.outcome;
  if (!out || !out.base.ok || !out.final || !out.final.ok) throw new Error(`${f.name}: nothing to import yet.`);
  if (out.partial) throw new Error(`${f.name}: the file is still being read.`);
  const keep = [f.committedId, f.replaceId].find((x) => x && ws.datasets.has(x)) ?? null;
  const id = keep ?? uniqueDatasetId(ws, f.name);
  const ds = await datasetOf(f, ws, id);
  const importRecord = await recordOf(f);
  let next: Workspace;
  if (keep) {
    next = replaceImported(ws, keep, ds, importRecord);
    const e = next.datasets.get(keep)!;
    if (e.name !== f.name) next = { ...next, datasets: new Map(next.datasets).set(keep, { ...e, name: f.name }) };
  } else next = addImportedDataset(ws, { name: f.name, dataset: ds, importRecord }).workspace;
  remember(toRemembered(f.name, out.base.scan.columnNames, f.draft, f.overrides, f.choices, f.numeric));
  sourceBytes.set(id, f.bytes);
  // A clean import replaces any earlier "Needs fixing" state or fix.
  next = setFixState(next, id, { needsFixing: null, fixedBy: null });
  return { ws: next, id, dataset: ds };
}

/** The file's fields as read, when the scan read them but could not type them (a "breaking" problem). */
export function breaking(out: FileDraft["outcome"]): boolean {
  return isBreaking(out);
}

/** The source bytes of each imported dataset, while in memory (Fix Dataset decodes them again). */
export const sourceBytes = new Map<string, Uint8Array>();

/** A file that cannot be typed: its fields as text, marked "Needs fixing", with the table as read. */
async function commitNeedsFixing(f: FileDraft, ws: Workspace): Promise<{ ws: Workspace; id: string; dataset: CanonicalDataset }> {
  const out = f.outcome;
  if (!out || out.base.ok || !out.base.scan) throw new Error(`${f.name}: nothing to import yet.`);
  const scan = out.base.scan;
  // The fields as written (ragged rows whole), read with the layout the scan resolved.
  const raw = rawTableOfScan(f.bytes, f.draft, scan);
  const keep = [f.committedId, f.replaceId].find((x) => x && ws.datasets.has(x)) ?? null;
  const id = keep ?? uniqueDatasetId(ws, f.name);
  const prev = ws.datasets.get(id);
  const version = prev && prev.versions.length > 1 ? Math.max(...prev.versions.map((v) => v.version)) + 1 : 1;
  let ds = await textDataset(raw, id);
  if (version !== 1) ds = await createDataset({ id, columns: ds.columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version });
  let next: Workspace;
  if (keep) {
    next = replaceImported(ws, keep, ds);
    const e = next.datasets.get(keep)!;
    if (e.name !== f.name) next = { ...next, datasets: new Map(next.datasets).set(keep, { ...e, name: f.name }) };
  } else next = addImportedDataset(ws, { name: f.name, dataset: ds }).workspace;
  next = setFixState(next, id, { needsFixing: { reasons: out.base.errors, raw }, fixedBy: null });
  sourceBytes.set(id, f.bytes);
  return { ws: next, id, dataset: ds };
}

/** The session registry keeps one element per imported file: the new version is saved first, then the previous one removed. */
async function saveToSession(f: FileDraft, ds: CanonicalDataset): Promise<string | null> {
  try {
    const rec = await addRecord({
      type: "dataset",
      source: { page: "import", datasetName: f.name, datasetFingerprint: ds.fingerprint },
      title: f.name,
      origin: "import",
      facts: [
        { label: "Rows", value: String(ds.rowIds.length) },
        { label: "Columns", value: String(ds.columns.length) },
      ],
      slots: { dataset: ds },
      how: "auto",
      reuseIdentical: true,
    });
    if (f.registryId && f.registryId !== rec.id) await deleteRecord(f.registryId);
    return rec.id;
  } catch {
    // The session registry is a convenience (quota…): the import itself goes on.
    return f.registryId;
  }
}

function noteCommitted(f: FileDraft, id: string, ds: CanonicalDataset): void {
  lastCommitted.value = { id, name: f.name, dataset: ds, warnings: f.outcome?.final?.ok ? f.outcome.final.warnings : [], likelyIds: ds.columns.filter((c) => c.meta.identifierLike).map((c) => c.meta.name) };
}

let importChain: Promise<unknown> = Promise.resolve();

/** A successful scan imports the file at once (or updates its dataset); one at a time. */
export function autoImport(key: number, needsFixing = false): Promise<void> {
  const run = async () => {
    const f = entry(key);
    if (!f || f.scanning || !(needsFixing ? breaking(f.outcome) : isReady(f))) return;
    const r = needsFixing ? await commitNeedsFixing(f, workspace.value) : await commitEntry(f, workspace.value);
    // The import was reset meanwhile (a new session…): nothing to add.
    if (!entry(key)) return;
    adoptWorkspace(r.ws);
    const registryId = await saveToSession(f, r.dataset);
    update(key, { committedId: r.id, replaceId: null, registryId, imports: f.imports + 1 });
    if (currentKey.value === key) {
      if (needsFixing) lastCommitted.value = null;
      else noteCommitted(entry(key)!, r.id, r.dataset);
    }
  };
  const p = importChain.then(run, run);
  importChain = p.catch(() => undefined);
  return p;
}

/** The current file's dataset id in the session (scanning first when needed). */
export async function commitImport(): Promise<string> {
  const f = cur.value;
  if (!f) throw new Error("Nothing to import: choose a file first.");
  // A pending re-scan (an option just changed) runs now, so the dataset holds the latest choices.
  const pending = timer !== null;
  if (timer) clearTimeout(timer);
  timer = null;
  if (pending || !f.outcome || f.scanning) await scanNow();
  await importChain;
  const after = cur.value;
  if (!after?.committedId) throw new Error(`${f.name}: the scan failed, nothing was imported.`);
  return after.committedId;
}

export { TUTORIAL_FILE_NAME };

/**
 * Import the embedded tutorial dataset [D20] through the normal path (scan, findings, add to the
 * session), so its findings card shows what the importer noticed.
 */
/** Import one table file into the session (as the Import view does) and save it to the session as a dataset. */
export async function importTableFile(file: File): Promise<string> {
  await selectFiles([file]);
  const f = cur.value;
  if (!f || f.scanning || !f.outcome) await scanNow();
  return commitImport();
}

export async function importTutorial(text: string = TUTORIAL_CSV): Promise<string> {
  if (!text) throw new Error("The tutorial dataset is not in this build.");
  await selectFiles([new File([text], TUTORIAL_FILE_NAME, { type: "text/csv" })]);
  const f = cur.value;
  if (!f || f.scanning || !f.outcome) await scanNow();
  return commitImport();
}

/** Every file's dataset id in the session (they are imported as soon as scanned). */
export async function commitAll(): Promise<string[]> {
  await importChain;
  return files.value.map((f) => f.committedId).filter((x): x is string => !!x);
}


