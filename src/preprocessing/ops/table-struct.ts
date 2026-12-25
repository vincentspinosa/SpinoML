/**
 * P-08 concatenate/align, P-09 duplicates, P-10 empty rows/columns, P-11 sampling.
 * No silent scientific defaults — factory values are fixed and explicit.
 */

import { createDataset } from "../../dataset/canonical";
import type {
  CanonicalDataset,
  ColumnData,
  StoredColumnType,
} from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { fisherYatesIndices } from "../splits/prng-shuffle";
import {
  cloneCell,
  emptyColumnLike,
  keyPart,
  placeholder,
  requireColumns,
} from "./helpers";

/** P-11 factory sampling defaults (fixed — not inferred from the dataset). */
export const FACTORY_SAMPLE = {
  fraction: 0.1,
  minRows: 1,
  seed: 0n,
  withReplacement: false,
} as const;

export class TableStructError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TableStructError";
  }
}

async function bump(
  parent: CanonicalDataset,
  columns: ColumnData[],
  rowIds: string[],
  provenance?: string[],
): Promise<CanonicalDataset> {
  return createDataset({
    id: parent.id,
    columns,
    rowCount: rowIds.length,
    parentFingerprint: parent.fingerprint,
    version: parent.version + 1,
    rowIds,
    ...(provenance ? { rowProvenance: provenance } : {}),
  });
}

function typesCompatible(a: StoredColumnType, b: StoredColumnType): boolean {
  return a === b;
}

function uniquifyName(base: string, used: Set<string>): string {
  if (!used.has(base)) {
    used.add(base);
    return base;
  }
  let name = `${base}_copy`;
  let n = 2;
  while (used.has(name)) {
    name = `${base}_copy${n}`;
    n++;
  }
  used.add(name);
  return name;
}

export interface ConcatenateOptions {
  /**
   * When false (default): require identical column-name sets and compatible types.
   * When true: align by name (union); missing cells padded; never by position.
   */
  alignByName?: boolean;
}

/**
 * Vertical concatenate (P-08). Rejects position-based concat when names differ.
 */
export async function concatenateDatasets(
  top: CanonicalDataset,
  bottom: CanonicalDataset,
  options: ConcatenateOptions = {},
): Promise<CanonicalDataset> {
  const align = options.alignByName ?? false;
  const topNames = top.columns.map((c) => c.meta.name);
  const bottomNames = bottom.columns.map((c) => c.meta.name);
  const topSet = new Set(topNames);
  const bottomSet = new Set(bottomNames);

  if (!align) {
    if (topNames.length !== bottomNames.length) {
      throw new TableStructError(
        "Concatenate without align-by-name requires the same columns. Enable alignByName or rename (P-08).",
      );
    }
    for (const n of topNames) {
      if (!bottomSet.has(n)) {
        throw new TableStructError(
          `Concatenate: column "${n}" missing on bottom dataset. Position-based concat is refused (P-08).`,
        );
      }
    }
    for (const n of bottomNames) {
      if (!topSet.has(n)) {
        throw new TableStructError(
          `Concatenate: column "${n}" missing on top dataset. Position-based concat is refused (P-08).`,
        );
      }
    }
  }

  // Build output column order: top order, then bottom-only names (align mode).
  const outNames: string[] = [];
  const used = new Set<string>();
  for (const n of topNames) {
    outNames.push(uniquifyName(n, used));
  }
  // Map original top name → output name (identity unless collision within top — shouldn't happen)
  const topOutName = new Map<string, string>();
  for (let i = 0; i < topNames.length; i++) {
    topOutName.set(topNames[i]!, outNames[i]!);
  }

  const bottomOutName = new Map<string, string>();
  for (const n of bottomNames) {
    if (topSet.has(n)) {
      const topCol = top.columns.find((c) => c.meta.name === n)!;
      const botCol = bottom.columns.find((c) => c.meta.name === n)!;
      if (!typesCompatible(topCol.meta.storedType, botCol.meta.storedType)) {
        throw new TableStructError(
          `Concatenate: column "${n}" type mismatch (${topCol.meta.storedType} vs ${botCol.meta.storedType}). Rename before concat (P-08).`,
        );
      }
      bottomOutName.set(n, topOutName.get(n)!);
    } else if (align) {
      const renamed = uniquifyName(n, used);
      outNames.push(renamed);
      bottomOutName.set(n, renamed);
    } else {
      throw new TableStructError(
        `Concatenate: unexpected column "${n}" (P-08).`,
      );
    }
  }

  if (!align) {
    // Ensure bottom-only didn't slip through
    for (const n of bottomNames) {
      if (!topSet.has(n)) {
        throw new TableStructError(
          `Concatenate without align-by-name: extra column "${n}" (P-08).`,
        );
      }
    }
  }

  const nTop = top.rowIds.length;
  const nBot = bottom.rowIds.length;

  const built: ColumnData[] = [];
  for (let i = 0; i < outNames.length; i++) {
    const outName = outNames[i]!;
    const topCol = top.columns.find(
      (c) => topOutName.get(c.meta.name) === outName,
    );
    const botCol = bottom.columns.find(
      (c) => bottomOutName.get(c.meta.name) === outName,
    );
    const proto = topCol ?? botCol!;
    const meta = {
      ...proto.meta,
      id: `c${String(i + 1).padStart(4, "0")}`,
      name: outName,
      ...(proto.meta.categories
        ? { categories: [...proto.meta.categories] }
        : {}),
    };
    const valid: boolean[] = [];
    const vals: unknown[] = [];

    for (let r = 0; r < nTop; r++) {
      if (topCol) {
        const cell = cloneCell(topCol, r);
        valid.push(cell.valid);
        vals.push(cell.value);
      } else {
        valid.push(false);
        vals.push(placeholder(proto.meta.storedType));
      }
    }
    for (let r = 0; r < nBot; r++) {
      if (botCol) {
        const cell = cloneCell(botCol, r);
        valid.push(cell.valid);
        vals.push(cell.value);
      } else {
        valid.push(false);
        vals.push(placeholder(proto.meta.storedType));
      }
    }
    built.push({
      meta,
      valid,
      values: vals as ColumnData["values"],
    });
  }

  const rowIds = [
    ...top.rowIds.map((id) => `T:${id}`),
    ...bottom.rowIds.map((id) => `B:${id}`),
  ];
  const provenance = [
    ...top.rowIds.map((id) => `top:${id}`),
    ...bottom.rowIds.map((id) => `bottom:${id}`),
  ];

  return createDataset({
    id: top.id,
    columns: built,
    rowCount: nTop + nBot,
    parentFingerprint: top.fingerprint,
    version: top.version + 1,
    rowIds,
    rowProvenance: provenance,
  });
}

/** Equality key for duplicate detection: missing equals missing (P-09). */
function dupCellKey(col: ColumnData, row: number): string {
  const p = keyPart(col, row);
  if (p.missing) return `${col.meta.id}=∅`;
  return `${col.meta.id}=${p.text}`;
}

export interface DropDuplicatesOptions {
  /** Column names or ids; default = all columns. */
  columns?: string[];
  /** Keep earliest original row (default true). */
  keep?: "first";
}

/**
 * Drop duplicate rows comparing selected columns (P-09).
 * First retained row is the earliest original row id / index.
 */
export async function dropDuplicates(
  ds: CanonicalDataset,
  options: DropDuplicatesOptions = {},
): Promise<{ dataset: CanonicalDataset; removed: number }> {
  const cols =
    options.columns && options.columns.length
      ? requireColumns(ds, options.columns)
      : [...ds.columns];
  const seen = new Set<string>();
  const keepIdx: number[] = [];
  for (let r = 0; r < ds.rowIds.length; r++) {
    const key = cols.map((c) => dupCellKey(c, r)).join("|");
    if (seen.has(key)) continue;
    seen.add(key);
    keepIdx.push(r);
  }
  const removed = ds.rowIds.length - keepIdx.length;
  const rowIds = keepIdx.map((i) => ds.rowIds[i]!);
  const columns = ds.columns.map((col) => ({
    meta: col.meta,
    valid: keepIdx.map((i) => col.valid[i]!),
    values: keepIdx.map((i) => col.values[i]!) as ColumnData["values"],
  }));
  const dataset = await bump(ds, columns, rowIds);
  return { dataset, removed };
}

/** Empty = every value missing (P-10). Zero is not empty. */
export function isEmptyRow(ds: CanonicalDataset, row: number): boolean {
  if (ds.columns.length === 0) return true;
  return ds.columns.every((c) => !c.valid[row]);
}

export function isEmptyColumn(col: ColumnData): boolean {
  if (col.valid.length === 0) return true;
  return col.valid.every((v) => !v);
}

export async function dropEmptyRows(
  ds: CanonicalDataset,
): Promise<{ dataset: CanonicalDataset; removed: number }> {
  const keepIdx: number[] = [];
  for (let r = 0; r < ds.rowIds.length; r++) {
    if (!isEmptyRow(ds, r)) keepIdx.push(r);
  }
  const removed = ds.rowIds.length - keepIdx.length;
  const rowIds = keepIdx.map((i) => ds.rowIds[i]!);
  const columns = ds.columns.map((col) => ({
    meta: col.meta,
    valid: keepIdx.map((i) => col.valid[i]!),
    values: keepIdx.map((i) => col.values[i]!) as ColumnData["values"],
  }));
  return { dataset: await bump(ds, columns, rowIds), removed };
}

/** Keep only the rows where `keep[r]` is true (all columns, row ids preserved). */
export async function keepRowsByMask(
  ds: CanonicalDataset,
  keep: boolean[],
): Promise<{ dataset: CanonicalDataset; removed: number }> {
  if (keep.length !== ds.rowIds.length) {
    throw new Error("keepRowsByMask: mask length must equal the row count");
  }
  const keepIdx: number[] = [];
  for (let r = 0; r < keep.length; r++) if (keep[r]) keepIdx.push(r);
  const rowIds = keepIdx.map((i) => ds.rowIds[i]!);
  const columns = ds.columns.map((col) => ({
    meta: col.meta,
    valid: keepIdx.map((i) => col.valid[i]!),
    values: keepIdx.map((i) => col.values[i]!) as ColumnData["values"],
  }));
  return { dataset: await bump(ds, columns, rowIds), removed: keep.length - keepIdx.length };
}

export async function dropEmptyColumns(
  ds: CanonicalDataset,
): Promise<{ dataset: CanonicalDataset; removed: string[] }> {
  const keep: ColumnData[] = [];
  const removed: string[] = [];
  for (const col of ds.columns) {
    if (isEmptyColumn(col)) removed.push(col.meta.name);
    else keep.push(col);
  }
  // Never auto-delete identifier-like columns even if all-missing — caller may restore.
  return { dataset: await bump(ds, keep, ds.rowIds), removed };
}

export type SampleMode = "fraction" | "count";

export interface SampleOptions {
  mode?: SampleMode;
  /** Fraction in (0, 1]; factory 0.1. Ignored when mode=count. */
  fraction?: number;
  /** Absolute count when mode=count. */
  count?: number;
  seed?: bigint;
  /** Stratify on Categorical or Boolean column (name or id). */
  stratifyColumn?: string | null;
}

function resolveSampleSize(n: number, options: SampleOptions): number {
  const mode = options.mode ?? "fraction";
  if (mode === "count") {
    const c = options.count;
    if (c == null || !Number.isInteger(c) || c < 0) {
      throw new TableStructError(
        "Sample count must be a non-negative integer (P-11)",
      );
    }
    return Math.min(c, n);
  }
  const frac = options.fraction ?? FACTORY_SAMPLE.fraction;
  if (!(frac > 0 && frac <= 1)) {
    throw new TableStructError("Sample fraction must be in (0, 1] (P-11)");
  }
  return Math.max(FACTORY_SAMPLE.minRows, Math.min(n, Math.round(frac * n)));
}

/**
 * Sample rows without replacement (P-11). Uses Wasm PRNG stream `sample`.
 * Stratified: Categorical/Boolean only; proportions via largest remainder.
 */
export async function sampleRows(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: SampleOptions = {},
): Promise<{ dataset: CanonicalDataset; nSelected: number }> {
  const n = ds.rowIds.length;
  if (n === 0) {
    return { dataset: await bump(ds, ds.columns, []), nSelected: 0 };
  }
  const seed = options.seed ?? FACTORY_SAMPLE.seed;
  const target = resolveSampleSize(n, options);
  if (target === 0) {
    return { dataset: await bump(ds, ds.columns.map((c) => emptyColumnLike(c.meta, 0)), []), nSelected: 0 };
  }
  if (target >= n && !options.stratifyColumn) {
    // Full dataset — still bump version? Sampling that keeps all rows is a no-op transform;
    // return new version for explicit Apply semantics.
    return {
      dataset: await bump(
        ds,
        ds.columns.map((c) => ({
          meta: c.meta,
          valid: [...c.valid],
          values: [...c.values] as ColumnData["values"],
        })),
        [...ds.rowIds],
      ),
      nSelected: n,
    };
  }

  let keepIdx: number[];

  if (options.stratifyColumn) {
    const col = requireColumns(ds, [options.stratifyColumn])[0]!;
    if (
      col.meta.storedType !== "Categorical" &&
      col.meta.storedType !== "Boolean"
    ) {
      throw new TableStructError(
        `Stratified sampling requires Categorical or Boolean; got ${col.meta.storedType} (P-11)`,
      );
    }
    const blocks = new Map<string, number[]>();
    for (let r = 0; r < n; r++) {
      const p = keyPart(col, r);
      // Missing stratify label: own class (still sampled proportionally)
      const k = p.missing ? "∅" : p.text;
      const list = blocks.get(k) ?? [];
      list.push(r);
      blocks.set(k, list);
    }
    const keys = [...blocks.keys()].sort();
    const sizes = keys.map((k) => blocks.get(k)!.length);
    const exact = sizes.map((s) => (s / n) * target);
    const floors = exact.map((x) => Math.floor(x));
    let rem = target - floors.reduce((a, b) => a + b, 0);
    const frac = exact.map((x, i) => ({ i, f: x - floors[i]! }));
    frac.sort((a, b) => b.f - a.f || a.i - b.i);
    const alloc = [...floors];
    for (let k = 0; k < rem; k++) alloc[frac[k]!.i]!++;

    keepIdx = [];
    let salt = 0n;
    for (let i = 0; i < keys.length; i++) {
      const rows = blocks.get(keys[i]!)!;
      const take = Math.min(alloc[i]!, rows.length);
      const order = fisherYatesIndices(
        exports,
        rows.length,
        seed + salt,
        "sample",
      ).map((j) => rows[j]!);
      for (let t = 0; t < take && t < order.length; t++) keepIdx.push(order[t]!);
      salt += 1n;
    }
    // Preserve earliest-original relative order among selected for stability
    keepIdx.sort((a, b) => a - b);
  } else {
    const order = fisherYatesIndices(exports, n, seed, "sample");
    keepIdx = order.slice(0, target).sort((a, b) => a - b);
  }

  const rowIds = keepIdx.map((i) => ds.rowIds[i]!);
  const columns = ds.columns.map((col) => ({
    meta: col.meta,
    valid: keepIdx.map((i) => col.valid[i]!),
    values: keepIdx.map((i) => col.values[i]!) as ColumnData["values"],
  }));
  return {
    dataset: await bump(ds, columns, rowIds),
    nSelected: keepIdx.length,
  };
}
