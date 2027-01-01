import {
  type CanonicalDataset,
  type ColumnData,
  type ColumnMeta,
  formatRowId,
} from "./types";

/** How many values are written at once. */
const PIECE = 8192;

const written = (values: readonly unknown[]): unknown[] => values.map((v) => (typeof v === "bigint" ? v.toString() : v));

/**
 * The text that a fingerprint is made from, by pieces: the JSON of the dataset (columns as stored, row ids
 * included). Written at once, it would take several times the memory of the data.
 */
function* fingerprintText(ds: Omit<CanonicalDataset, "fingerprint">): Generator<string> {
  function* list(values: readonly unknown[]): Generator<string> {
    yield "[";
    for (let i = 0; i < values.length; i += PIECE) {
      yield (i ? "," : "") + JSON.stringify(written(values.slice(i, i + PIECE))).slice(1, -1);
    }
    yield "]";
  }
  if (ds.rowIds.length * (ds.columns.length + 1) <= PIECE) {
    // A few rows, as in most predictions: the same text in one piece, which is faster.
    const columns = ds.columns.map((c) => ({ meta: c.meta, valid: c.valid, values: written(c.values) }));
    yield JSON.stringify({ id: ds.id, version: ds.version, parentFingerprint: ds.parentFingerprint, rowIds: ds.rowIds, rowProvenance: ds.rowProvenance ?? null, columns });
    return;
  }
  yield `{"id":${JSON.stringify(ds.id)},"version":${JSON.stringify(ds.version)},"parentFingerprint":${JSON.stringify(ds.parentFingerprint)},"rowIds":`;
  yield* list(ds.rowIds);
  yield ',"rowProvenance":';
  if (ds.rowProvenance) yield* list(ds.rowProvenance);
  else yield "null";
  yield ',"columns":[';
  for (const [k, c] of ds.columns.entries()) {
    yield `${k ? "," : ""}{"meta":${JSON.stringify(c.meta)},"valid":`;
    yield* list(c.valid);
    yield ',"values":';
    yield* list(c.values);
    yield "}";
  }
  yield "]}";
}

/** SHA-256 of the dataset, as hexadecimal. */
export async function fingerprintDataset(
  ds: Omit<CanonicalDataset, "fingerprint">,
): Promise<string> {
  // Node.js takes the pieces one after the other; a browser only knows how to take the whole text.
  const node = globalThis.process?.getBuiltinModule?.("node:crypto");
  if (node) {
    const hash = node.createHash("sha256");
    for (const piece of fingerprintText(ds)) hash.update(piece);
    return hash.digest("hex");
  }
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode([...fingerprintText(ds)].join("")));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function createDataset(args: {
  id: string;
  columns: ColumnData[];
  rowCount: number;
  parentFingerprint?: string | null;
  version?: number;
  /** When omitted, assigns r000…001 in order (import). Transforms must pass preserved ids. */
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

/** identifier-like rule (flag only; never auto-delete). */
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
  return count >= 20 && seen.size === count; // with fewer rows, values that are all different say nothing
}
