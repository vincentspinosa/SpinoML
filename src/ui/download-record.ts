/**
 * Download what the user created (MVP: nothing is kept after the tab closes, so every created
 * element has a Download button where it is made). An element is downloaded as one ZIP holding it
 * and the elements it references (a script run brings its datasets), with readable copies (a
 * dataset's CSV); the same ZIP can be uploaded again on the page of its type. Downloading marks the
 * elements as kept, so closing the tab no longer warns about them.
 */
import { slug, writeArchive, type ArchiveElement, type ReadableFile } from "../archive/archive";
import { datasetToCsv } from "../dataset/csv-export";
import type { CanonicalDataset } from "../dataset/types";
import { TYPE_LABEL, type ElementType } from "../registry/formats";
import { getSlot, sessionRecords, markDownloaded, type SessionRecord } from "../registry/store";
import { downloadBlob } from "./download";
import { fileName, namePart as part, TYPE_WORD } from "../app-core/names";

export { fileName };

/** The record and, recursively, every record it references. */
function withReferences(rec: SessionRecord): SessionRecord[] {
  const byId = new Map(sessionRecords.value.map((r) => [r.id, r]));
  const out = new Map<string, SessionRecord>();
  const visit = (r: SessionRecord) => {
    if (out.has(r.id)) return;
    out.set(r.id, r);
    for (const ids of Object.values(r.refs ?? {}))
      for (const id of ids) {
        const ref = byId.get(id);
        if (ref) visit(ref);
      }
  };
  visit(rec);
  return [...out.values()];
}

async function elementOf(r: SessionRecord): Promise<ArchiveElement> {
  const slots: Record<string, unknown> = {};
  for (const s of r.slots) slots[s] = await getSlot(r.id, s);
  return {
    uid: r.id,
    type: r.type,
    title: r.title,
    ...(r.name ? { name: r.name } : {}),
    createdAt: r.createdAt,
    ...(r.status ? { status: r.status } : {}),
    facts: r.facts,
    source: r.source,
    how: r.how,
    ...(r.origin ? { origin: r.origin } : {}),
    ...(r.refs ? { refs: r.refs } : {}),
    slots,
  };
}

function readableCopies(e: ArchiveElement): ReadableFile[] {
  const ds = e.slots.dataset as CanonicalDataset | undefined;
  if (e.type === "dataset" && ds && Array.isArray(ds.columns) && Array.isArray(ds.rowIds)) return [{ name: `${slug(e.name ?? e.title).replace(/\.(csv|tsv|tab|txt)$/i, "")}.csv`, data: datasetToCsv(ds) }];
  return [];
}

/** The newest element of one of these types, if any. */
export function latestOf(...types: ElementType[]): SessionRecord | null {
  return sessionRecords.value.find((r) => types.includes(r.type)) ?? null;
}

/** Mark the newest element of each type (and what it references) as downloaded. */
export function markLatestDownloaded(...types: ElementType[]): void {
  const ids: string[] = [];
  for (const t of types) {
    const rec = latestOf(t);
    if (rec) ids.push(...withReferences(rec).map((r) => r.id));
  }
  markDownloaded(ids);
}

/** What distinguishes an element in its file name: its name, without the dataset's and the type's words. */
function detailOf(rec: SessionRecord): string | null {
  let d = rec.name ?? rec.title;
  const ds = rec.source.datasetName;
  if (ds) for (const w of [ds, ds.replace(/\.(csv|tsv|txt)$/i, "")]) d = d.split(w).join(" ");
  for (const label of [TYPE_LABEL[rec.type].split(" (")[0]!, TYPE_WORD[rec.type].replace(/-/g, " ")]) d = d.replace(new RegExp(label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "i"), " ");
  d = d.replace(/^[\s—–:·-]+|[\s—–:·-]+$/g, "");
  const out = part(d);
  return out || null;
}

/** One element and what it references, as the ZIP its Download button writes. */
export async function recordArchive(rec: SessionRecord): Promise<Uint8Array> {
  const elements: ArchiveElement[] = [];
  for (const r of withReferences(rec)) elements.push(await elementOf(r));
  return writeArchive(elements, { contents: ["element"], readable: readableCopies });
}

/** Download one element (with what it references) as a ZIP that can be uploaded again. */
export async function downloadRecord(rec: SessionRecord | null | undefined): Promise<string> {
  if (!rec) throw new Error("Nothing to download yet.");
  const records = withReferences(rec);
  const bytes = await recordArchive(rec);
  const name = fileName({ type: TYPE_WORD[rec.type], subject: rec.source.datasetName, detail: detailOf(rec), ext: "zip" });
  downloadBlob(name, bytes, "application/zip");
  markDownloaded(records.map((r) => r.id));
  return name;
}

/** Mark every element of these types as downloaded (a dashboard downloaded at once). */
export function markTypesDownloaded(...types: ElementType[]): void {
  markDownloaded(sessionRecords.value.filter((r) => types.includes(r.type)).map((r) => r.id));
}

/** A dataset was downloaded (its CSV): the session's dataset elements holding it are kept. */
export async function markDatasetDownloaded(fingerprint: string): Promise<void> {
  const ids: string[] = [];
  for (const r of sessionRecords.value) {
    if (r.type !== "dataset" || !r.slots.includes("dataset")) continue;
    const ds = await getSlot<CanonicalDataset>(r.id, "dataset");
    if (ds?.fingerprint === fingerprint) ids.push(r.id);
  }
  markDownloaded(ids);
}
