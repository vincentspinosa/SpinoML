/**
 * Session registry: everything the user created during this visit (datasets, scripts, model
 * configurations, trainings, prediction runs, plots), so one page can use what another page made.
 * It lives in memory only: nothing is written to the browser, and closing the tab clears it. Each
 * element remembers whether the user downloaded it, so the app can warn before the tab closes.
 */
import { signal, computed } from "@preact/signals";
import type { ElementType } from "./formats";
import { contentHash } from "./canonical";
import { uniqueName } from "./names";

export interface SessionRecord {
  id: string;
  type: ElementType;
  createdAt: string;
  source: { page: string; datasetName: string | null; datasetFingerprint: string | null };
  /** The default name, given when it was created (unique within its type). */
  title: string;
  /** The name the user gave it, if any (unique within its type); shown instead of `title`. */
  name?: string;
  /** Main elements: their parts, by role ("datasets", "model", "config"…), as record ids. */
  refs?: Record<string, string[]>;
  /** Datasets: imported by the user, made by a script, or an imported dataset changed by a Fix script. */
  origin?: "import" | "script" | "fix";
  /** Key facts shown with the element. */
  facts: Array<{ label: string; value: string }>;
  /** Names of the stored contents (e.g. "model", "outputs", "metrics"). */
  slots: string[];
  contentHash: string;
  /** "finished", "paused at epoch N", … */
  status?: string;
  how: "auto" | "manual" | "import";
  /** The user downloaded it (or it came from a file they already have). */
  downloaded?: boolean;
}

export interface NewRecord {
  type: ElementType;
  source: SessionRecord["source"];
  title: string;
  facts?: SessionRecord["facts"];
  slots: Record<string, unknown>;
  status?: string;
  how: SessionRecord["how"];
  createdAt?: string;
  name?: string;
  refs?: Record<string, string[]>;
  origin?: SessionRecord["origin"];
  /** Return the existing element of the same type and content instead of adding a copy. */
  reuseIdentical?: boolean;
}

/** The name shown for an element: the user's, else the default one. */
export const displayName = (r: Pick<SessionRecord, "name" | "title">): string => r.name ?? r.title;

/** Every name in use for a type (default and user names), except one element's. */
export function namesOfType(type: ElementType, exceptId?: string): Set<string> {
  const out = new Set<string>();
  for (const r of sessionRecords.value) if (r.type === type && r.id !== exceptId) out.add(displayName(r));
  return out;
}

/** Newest first. */
export const sessionRecords = signal<SessionRecord[]>([]);

/** Elements created in this visit and not downloaded yet (imports count as already kept). */
export const notDownloaded = computed(() => sessionRecords.value.filter((r) => r.how !== "import" && !r.downloaded));

const slotsStore = new Map<string, unknown>();
const sortNewest = (list: SessionRecord[]) => [...list].sort((a, b) => (a.createdAt < b.createdAt ? 1 : a.createdAt > b.createdAt ? -1 : 0));

let n = 0;
const newId = () => `h_${Date.now().toString(36)}_${(n++).toString(36)}_${Math.random().toString(36).slice(2, 6)}`;

/** Add one element. */
export async function addRecord(r: NewRecord): Promise<SessionRecord> {
  const hash = await contentHash(r.slots);
  if (r.reuseIdentical) {
    const same = sessionRecords.value.find((x) => x.type === r.type && x.contentHash === hash);
    if (same) return same;
  }
  const taken = namesOfType(r.type);
  const rec: SessionRecord = {
    id: newId(),
    type: r.type,
    createdAt: r.createdAt ?? new Date().toISOString(),
    source: r.source,
    title: uniqueName(r.title, taken),
    ...(r.name ? { name: uniqueName(r.name, new Set([...taken, uniqueName(r.title, taken)])) } : {}),
    ...(r.refs ? { refs: r.refs } : {}),
    ...(r.origin ? { origin: r.origin } : {}),
    facts: r.facts ?? [],
    slots: Object.keys(r.slots),
    contentHash: hash,
    ...(r.status ? { status: r.status } : {}),
    how: r.how,
  };
  for (const [k, v] of Object.entries(r.slots)) slotsStore.set(`${rec.id}/${k}`, v);
  sessionRecords.value = sortNewest([rec, ...sessionRecords.value]);
  return rec;
}

/** One stored content of an element. */
export async function getSlot<T = unknown>(id: string, slot: string): Promise<T> {
  const key = `${id}/${slot}`;
  if (!slotsStore.has(key)) throw new Error(`Element ${id} has no "${slot}".`);
  return slotsStore.get(key) as T;
}

/** Remove one element and its contents. */
export async function deleteRecord(id: string): Promise<void> {
  const rec = sessionRecords.value.find((r) => r.id === id);
  for (const s of rec?.slots ?? []) slotsStore.delete(`${id}/${s}`);
  sessionRecords.value = sessionRecords.value.filter((r) => r.id !== id);
}

/** The user downloaded these elements: no warning for them when the tab closes. */
export function markDownloaded(ids: readonly string[]): void {
  if (!ids.length) return;
  const set = new Set(ids);
  sessionRecords.value = sessionRecords.value.map((r) => (set.has(r.id) && !r.downloaded ? { ...r, downloaded: true } : r));
}

/** Remove everything. */
export function clearSession(): void {
  slotsStore.clear();
  sessionRecords.value = [];
  lastExplicit.clear();
}

// ── Deduplication: automatic saves vs the last explicit save of the same page ──────────

const lastExplicit = new Map<string, { hash: string; at: string; id: string }>();

/** Explicit save (Save Script, Save Model, Save Plot). Saving the same content twice in a row records it once. */
export async function saveExplicit(key: string, r: Omit<NewRecord, "how">): Promise<SessionRecord | null> {
  const last = lastExplicit.get(key);
  if (last && last.hash === (await contentHash(r.slots))) return null;
  const rec = await addRecord({ ...r, how: "manual" });
  lastExplicit.set(key, { hash: rec.contentHash, at: rec.createdAt, id: rec.id });
  return rec;
}

/** Automatic save (a run, the start of a training): skipped when equal to the last explicit save of the same page. */
export async function saveAuto(key: string, r: Omit<NewRecord, "how">): Promise<{ record: SessionRecord | null; skippedSameAs: string | null }> {
  const hash = await contentHash(r.slots);
  const last = lastExplicit.get(key);
  if (last && last.hash === hash) return { record: null, skippedSameAs: last.at };
  return { record: await addRecord({ ...r, how: "auto" }), skippedSameAs: null };
}

/** Test hook: empty the registry. */
export async function resetSessionForTests(): Promise<void> {
  clearSession();
}
