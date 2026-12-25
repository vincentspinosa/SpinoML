import { signal } from "@preact/signals";
import { downloadName, safeNamePart, stamp } from "../app-core/names";

/** File naming lives in the shared core (also used by the Node.js SDK). */
export { downloadName, safeNamePart, stamp };
/** Save bytes or text as a file (no network: a Blob URL clicked through a temporary link). */
export function downloadBlob(name: string, data: Uint8Array | string, mime: string): void {
  const part: BlobPart = typeof data === "string" ? data : (data as Uint8Array<ArrayBuffer>);
  const url = URL.createObjectURL(new Blob([part], { type: mime }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Bytes of a File / Blob (FileReader fallback for environments without Blob.arrayBuffer). */
export async function readBytes(blob: Blob): Promise<Uint8Array> {
  if (typeof blob.arrayBuffer === "function") return new Uint8Array(await blob.arrayBuffer());
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(new Uint8Array(r.result as ArrayBuffer));
    r.onerror = () => reject(r.error ?? new Error("The file could not be read"));
    r.readAsArrayBuffer(blob);
  });
}

export interface DownloadFile {
  name: string;
  data: Uint8Array | string;
  mime: string;
}

/** Sidecar describing where a downloaded dataset comes from (fingerprint and version). */
export function sidecarFile(baseName: string, info: { dataset: string; version: number; fingerprint: string; operation?: string; files: string[] }): DownloadFile {
  const body = {
    format: "spinoml-download-sidecar",
    formatVersion: 1,
    createdAt: new Date().toISOString(),
    dataset: info.dataset,
    version: info.version,
    fingerprint: info.fingerprint,
    ...(info.operation ? { operation: info.operation } : {}),
    files: info.files,
  };
  return { name: `${baseName}.sidecar.json`, data: `${JSON.stringify(body, null, 2)}\n`, mime: "application/json" };
}

/** Several files at once: one ZIP, or one download each. */
export type BundleChoice = "zip" | "separate";

/** The open question "one ZIP or one by one?" (the DownloadChoice dialog answers it). */
export const pendingBundle = signal<{ count: number; answer: (c: BundleChoice | null) => void } | null>(null);

let fixedAnswer: BundleChoice | null = null;
/** Tests: answer the question without the dialog (null: ask again). */
export function answerBundleForTests(c: BundleChoice | null): void {
  fixedAnswer = c;
}

function askBundle(count: number): Promise<BundleChoice | null> {
  if (fixedAnswer) return Promise.resolve(fixedAnswer);
  pendingBundle.value?.answer(null);
  return new Promise((resolve) => {
    pendingBundle.value = {
      count,
      answer: (c) => {
        pendingBundle.value = null;
        resolve(c);
      },
    };
  });
}

/**
 * Download one file; for several, the user chooses one ZIP or one download each (browsers may ask
 * permission for several downloads at once: audit 4.2.3). Returns the names actually downloaded
 * (none when the choice is cancelled).
 */
export async function downloadFiles(files: DownloadFile[], zipName: string): Promise<string[]> {
  if (!files.length) return [];
  if (files.length === 1) {
    downloadBlob(files[0]!.name, files[0]!.data, files[0]!.mime);
    return [files[0]!.name];
  }
  const choice = await askBundle(files.length);
  if (!choice) return [];
  if (choice === "separate") {
    for (const f of files) downloadBlob(f.name, f.data, f.mime);
    return files.map((f) => f.name);
  }
  const { zipStore } = await import("../project/zip");
  const enc = new TextEncoder();
  const used = new Set<string>();
  const entries = files.map((f) => {
    let name = f.name;
    for (let i = 2; used.has(name); i++) name = f.name.replace(/(\.[^.]+)?$/, (ext) => `_${i}${ext}`);
    used.add(name);
    return { path: name, data: typeof f.data === "string" ? enc.encode(f.data) : f.data };
  });
  const zip = zipStore(entries);
  const name = zipName.endsWith(".zip") ? zipName : `${zipName}.zip`;
  downloadBlob(name, zip, "application/zip");
  return [name];
}
