/**
 * Datasets travel to a worker once, by fingerprint: a payload's datasets are replaced with
 * `{ $dataset: fingerprint }` references (the worker resolves them with `resolveDatasets`, jobs.ts).
 * Shared by the page's job client and the Node SDK's worker pool.
 */
import type { CanonicalDataset } from "../dataset/types";

/** Find datasets in a payload (CanonicalDataset objects have id, fingerprint, rowIds and columns). */
export function isDataset(v: unknown): v is CanonicalDataset {
  return !!v && typeof v === "object" && typeof (v as CanonicalDataset).fingerprint === "string" && Array.isArray((v as CanonicalDataset).rowIds) && Array.isArray((v as CanonicalDataset).columns);
}
export function extractDatasets(value: unknown, found: Map<string, CanonicalDataset> = new Map()): { payload: unknown; datasets: Map<string, CanonicalDataset> } {
  const walk = (v: unknown): unknown => {
    if (isDataset(v)) {
      found.set(v.fingerprint, v);
      return { $dataset: v.fingerprint };
    }
    if (Array.isArray(v)) return v.map(walk);
    if (v && typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype) {
      const out: Record<string, unknown> = {};
      for (const [k, x] of Object.entries(v as Record<string, unknown>)) out[k] = walk(x);
      return out;
    }
    return v;
  };
  return { payload: walk(value), datasets: found };
}
