/**
 * Earlier versions kept the session, History and Default Values in the browser. Nothing created is
 * kept any more: their storage is deleted once at startup (safe to run again). The
 * remembered values stay; the former Settings are removed too.
 */
import { openConvenienceStore, type ConvenienceStore } from "../../settings/convenience-storage";

export const OLD_DATABASES = ["spinoml-history", "spinoml-session"] as const;
export const OLD_KEYS = ["spinoml.defaultValues.v1", "spinoml.settings.v2", "spinoml.personalDefaults.v1"] as const;

export async function removeOldStorage(force?: ConvenienceStore): Promise<void> {
  const idb = (globalThis as { indexedDB?: IDBFactory }).indexedDB;
  for (const name of OLD_DATABASES) {
    try {
      idb?.deleteDatabase(name);
    } catch {
      /* not available: nothing to delete */
    }
  }
  const store = openConvenienceStore(force);
  for (const key of OLD_KEYS) {
    try {
      await store.remove(key);
    } catch {
      /* already gone */
    }
    try {
      globalThis.localStorage?.removeItem(key);
    } catch {
      /* storage blocked */
    }
  }
}
