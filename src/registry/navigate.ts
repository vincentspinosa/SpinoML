/** One file's content, recognized by its format; and the contents of a session element. */
import type { ArtifactFormat } from "./formats";
import { formatOf } from "./formats";
import { getSlot, type SessionRecord } from "./store";

export interface ImportedItem {
  format: ArtifactFormat;
  value: unknown;
}

/** The contents of a session element (some slots only, e.g. the weights of a training). */
export async function loadRecordItems(rec: SessionRecord, slots: readonly string[] = rec.slots): Promise<ImportedItem[]> {
  const out: ImportedItem[] = [];
  for (const s of slots) {
    if (!rec.slots.includes(s)) continue;
    const value = await getSlot(rec.id, s);
    const f = formatOf(value);
    if (f) out.push({ format: f, value });
  }
  return out;
}
