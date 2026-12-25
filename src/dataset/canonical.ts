import {
  type CanonicalDataset,
  type ColumnData,
  type ColumnMeta,
  formatRowId,
} from "./types";

const textEncoder = new TextEncoder();

async function sha256Hex(data: Uint8Array): Promise<string> {
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  const digest = await crypto.subtle.digest("SHA-256", copy);
  return [...new Uint8Array(digest)]
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function serializeForFingerprint(ds: Omit<CanonicalDataset, "fingerprint">): Uint8Array {
  // Deterministic JSON: column order as stored; row ids included.
  const payload = {
    id: ds.id,
    version: ds.version,
    parentFingerprint: ds.parentFingerprint,
    rowIds: ds.rowIds,
    rowProvenance: ds.rowProvenance ?? null,
    columns: ds.columns.map((c) => ({
      meta: c.meta,
      valid: c.valid,
      values: c.values.map((v) =>
        typeof v === "bigint" ? v.toString() : v,
      ),
    })),
  };
  return textEncoder.encode(JSON.stringify(payload));
}

export async function fingerprintDataset(
  ds: Omit<CanonicalDataset, "fingerprint">,
): Promise<string> {
  return sha256Hex(serializeForFingerprint(ds));
}

export async function createDataset(args: {
  id: string;
  columns: ColumnData[];
  rowCount: number;
  parentFingerprint?: string | null;
  version?: number;
  /** When omitted, assigns r000…001 in order (F-28 import). Transforms must pass preserved ids. */
  rowIds?: string[];
  rowProvenance?: string[];
}): Promise<CanonicalDataset> {
  const rowIds =
    args.rowIds ??
    Array.from({ length: args.rowCount }, (_, i) => formatRowId(i));
  if (rowIds.length !== args.rowCount) {
    throw new Error(
      `rowIds length ${rowIds.length} does not match rowCount ${args.rowCount}`,
    );
  }
  if (args.rowProvenance && args.rowProvenance.length !== args.rowCount) {
    throw new Error("rowProvenance length must match rowCount");
  }
  for (const col of args.columns) {
    if (col.valid.length !== args.rowCount || col.values.length !== args.rowCount) {
      throw new Error(
        `Column ${col.meta.id} length mismatch: expected ${args.rowCount}`,
      );
    }
  }
  const partial = {
    id: args.id,
    version: args.version ?? 1,
    parentFingerprint: args.parentFingerprint ?? null,
    rowIds,
    ...(args.rowProvenance ? { rowProvenance: args.rowProvenance } : {}),
    columns: args.columns,
  };
  const fingerprint = await fingerprintDataset(partial);
  return { ...partial, fingerprint };
}

export function emptyColumn(
  meta: ColumnMeta,
  rowCount: number,
  fill: ColumnData["values"][number],
): ColumnData {
  return {
    meta,
    valid: Array.from({ length: rowCount }, () => false),
    values: Array.from({ length: rowCount }, () => fill) as ColumnData["values"],
  };
}

/** F-11 identifier-like rule (flag only; never auto-delete). */
export function isIdentifierLike(
  name: string,
  storedType: ColumnMeta["storedType"],
  values: ColumnData["values"],
  valid: boolean[],
): boolean {
  const lower = name.toLowerCase();
  if (
    lower === "id" ||
    lower === "uuid" ||
    lower === "guid" ||
    lower.endsWith("_id")
  ) {
    return true;
  }
  // Integer columns: by name only (an all-unique integer is often a real value).
  if (storedType !== "Text") return false;
  const seen = new Set<string>();
  let count = 0;
  for (let i = 0; i < valid.length; i++) {
    if (!valid[i]) continue;
    count++;
    const key = String(values[i]);
    if (seen.has(key)) return false;
    seen.add(key);
  }
  return count > 0 && seen.size === count;
}
