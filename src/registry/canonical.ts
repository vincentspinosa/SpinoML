/**
 * Canonical JSON (MVP plan 2.2): sorted keys, undefined dropped, bigint as decimal text, so the
 * same content always gives the same text — and the same `contentHash` (SHA-256).
 * Generalises the chart documents' serializer.
 */
import { sha256Hex } from "../models/bundle";

export function plainValue(v: unknown): unknown {
  if (typeof v === "bigint") return v.toString();
  if (Array.isArray(v)) return v.map(plainValue);
  if (ArrayBuffer.isView(v)) return Array.from(v as unknown as ArrayLike<number>);
  if (v && typeof v === "object") {
    const o = v as Record<string, unknown>;
    return Object.fromEntries(
      Object.keys(o)
        .sort()
        .filter((k) => o[k] !== undefined)
        .map((k) => [k, plainValue(o[k])]),
    );
  }
  return v;
}

export function canonicalJson(v: unknown): string {
  return JSON.stringify(plainValue(v));
}

/** SHA-256 hex of the canonical JSON of `v`. */
export function contentHash(v: unknown): Promise<string> {
  return sha256Hex(canonicalJson(v));
}
