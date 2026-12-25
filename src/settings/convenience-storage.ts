/**
 * D-06 convenience storage for personal defaults / locale preference.
 * Feature-test IndexedDB first, then localStorage. If both fail, export/import
 * remains available — never labeled as the reliable project save.
 */

export type ConvenienceStorageMode =
  | "indexeddb"
  | "localstorage"
  | "export_only";

export interface ConvenienceStorageProbe {
  mode: ConvenienceStorageMode;
  notice: string | null;
}

export interface ConvenienceStore {
  mode: ConvenienceStorageMode;
  get(key: string): Promise<string | null>;
  set(key: string, value: string): Promise<void>;
  remove(key: string): Promise<void>;
}

const IDB_NAME = "spinoml-convenience";
const IDB_STORE = "kv";
const IDB_VERSION = 1;

/** In-memory store for tests and export_only fallback. */
export function memoryConvenienceStore(
  initial: Record<string, string> = {},
): ConvenienceStore {
  const map = new Map(Object.entries(initial));
  return {
    mode: "export_only",
    async get(key) {
      return map.has(key) ? map.get(key)! : null;
    },
    async set(key, value) {
      map.set(key, value);
    },
    async remove(key) {
      map.delete(key);
    },
  };
}

function localStorageStore(): ConvenienceStore | null {
  try {
    if (typeof localStorage === "undefined") return null;
    const probe = "__spinoml_probe__";
    localStorage.setItem(probe, "1");
    localStorage.removeItem(probe);
    return {
      mode: "localstorage",
      async get(key) {
        return localStorage.getItem(key);
      },
      async set(key, value) {
        localStorage.setItem(key, value);
      },
      async remove(key) {
        localStorage.removeItem(key);
      },
    };
  } catch {
    return null;
  }
}

function openIdb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.onerror = () => reject(req.error ?? new Error("indexedDB open failed"));
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
  });
}

function indexedDbStore(): ConvenienceStore | null {
  try {
    if (typeof indexedDB === "undefined") return null;
    return {
      mode: "indexeddb",
      async get(key) {
        const db = await openIdb();
        return new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE, "readonly");
          const req = tx.objectStore(IDB_STORE).get(key);
          req.onsuccess = () => {
            const v = req.result;
            resolve(typeof v === "string" ? v : v == null ? null : String(v));
          };
          req.onerror = () => reject(req.error ?? new Error("idb get failed"));
        });
      },
      async set(key, value) {
        const db = await openIdb();
        return new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE, "readwrite");
          const req = tx.objectStore(IDB_STORE).put(value, key);
          req.onsuccess = () => resolve();
          req.onerror = () => reject(req.error ?? new Error("idb put failed"));
        });
      },
      async remove(key) {
        const db = await openIdb();
        return new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE, "readwrite");
          const req = tx.objectStore(IDB_STORE).delete(key);
          req.onsuccess = () => resolve();
          req.onerror = () =>
            reject(req.error ?? new Error("idb delete failed"));
        });
      },
    };
  } catch {
    return null;
  }
}

/**
 * Probe durable convenience storage (D-06).
 * Does not write personal defaults — only a capability probe.
 */
export function probeConvenienceStorage(): ConvenienceStorageProbe {
  if (typeof indexedDB !== "undefined") {
    return {
      mode: "indexeddb",
      notice: null,
    };
  }
  const ls = localStorageStore();
  if (ls) {
    return {
      mode: "localstorage",
      notice: null,
    };
  }
  return {
    mode: "export_only",
    notice:
      "Browser storage unavailable. Export and import personal defaults as JSON (D-06). " +
      "Convenience storage is never the reliable project save.",
  };
}

/**
 * Open the best available convenience store.
 * Pass `force` in tests to inject memory / a specific backend.
 */
export function openConvenienceStore(
  force?: ConvenienceStore,
): ConvenienceStore {
  if (force) return force;
  const idb = indexedDbStore();
  if (idb) return idb;
  const ls = localStorageStore();
  if (ls) return ls;
  return memoryConvenienceStore();
}

export const STORAGE_KEY_PERSONAL_DEFAULTS = "spinoml.personalDefaults.v1";
export const STORAGE_KEY_LOCALE_PREFERENCE = "spinoml.localePreference.v1";
