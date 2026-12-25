/**
 * One-hot encoding (P-23 / P-24).
 * Dense output only. Category order = F-08 (meta.categories / first appearance).
 * Factory: unknown → error; missing → error; dropFirst → false.
 * High-cardinality warning when categories > 50 (no silent frequency/binary swap).
 */

import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";

export const ONEHOT_HIGH_CARDINALITY = 50;
export const MISSING_CATEGORY_TOKEN = "__missing__";

export type UnknownPolicy = "error" | "ignore";
export type MissingPolicy = "error" | "explicit";

export interface OneHotOptions {
  /** Factory: error. ignore → all-zero row for that feature's one-hot block. */
  unknown?: UnknownPolicy;
  /** Factory: error. explicit → dedicated __missing__ category column. */
  missing?: MissingPolicy;
  /** Factory: false. When true, drop the first category in F-08 order. */
  dropFirst?: boolean;
}

export interface OneHotResult {
  dataset: CanonicalDataset;
  /** Set when category count exceeds ONEHOT_HIGH_CARDINALITY. */
  highCardinalityWarning?: string;
  categories: string[];
  outputNames: string[];
}

export async function oneHotEncode(
  ds: CanonicalDataset,
  columnId: string,
  options: OneHotOptions = {},
): Promise<OneHotResult> {
  const unknown = options.unknown ?? "error";
  const missing = options.missing ?? "error";
  const dropFirst = options.dropFirst ?? false;

  const colIdx = ds.columns.findIndex((c) => c.meta.id === columnId);
  if (colIdx < 0) throw new Error(`Unknown column id: ${columnId}`);
  const col = ds.columns[colIdx]!;
  if (col.meta.storedType !== "Categorical") {
    throw new Error("oneHotEncode requires a Categorical column (P-23)");
  }

  const categories = [...(col.meta.categories ?? [])];
  if (missing === "explicit") categories.push(MISSING_CATEGORY_TOKEN);
  if (categories.length === 0) {
    throw new Error("Categorical column has no categories");
  }

  let highCardinalityWarning: string | undefined;
  if (categories.length > ONEHOT_HIGH_CARDINALITY) {
    highCardinalityWarning =
      `One-hot of "${col.meta.name}" has ${categories.length} categories ` +
      `(>${ONEHOT_HIGH_CARDINALITY}). Dense one-hot is still used — no silent ` +
      `frequency/binary substitution (P-23).`;
  }

  const used = dropFirst ? categories.slice(1) : categories;
  if (used.length === 0) {
    throw new Error("dropFirst removed every category");
  }

  for (let r = 0; r < ds.rowIds.length; r++) {
    if (!col.valid[r]) {
      if (missing === "error") {
        throw new Error(
          `Missing in "${col.meta.name}" during one-hot (factory error; set missing: "explicit")`,
        );
      }
      continue;
    }
    const v = String(col.values[r]);
    if (!categories.includes(v) && v !== MISSING_CATEGORY_TOKEN) {
      if (unknown === "error") {
        throw new Error(
          `Unknown category "${v}" in "${col.meta.name}" (factory error; set unknown: "ignore")`,
        );
      }
      // ignore: all-zero handled below
    }
  }

  const outputNames = used.map((cat) => `${col.meta.name}_${cat}`);
  const newCols: ColumnData[] = used.map((cat, i) => {
    const values = ds.rowIds.map((_, r) => {
      if (!col.valid[r]) {
        return cat === MISSING_CATEGORY_TOKEN ? 1 : 0;
      }
      const v = String(col.values[r]);
      if (!categories.includes(v)) {
        // unknown + ignore → all zeros
        return 0;
      }
      return v === cat ? 1 : 0;
    });
    return {
      meta: {
        id: `${col.meta.id}_oh${String(i + 1).padStart(3, "0")}`,
        name: `${col.meta.name}_${cat}`,
        storedType: "Float" as const,
        identifierLike: false,
      },
      valid: Array.from({ length: ds.rowIds.length }, () => true),
      values,
    };
  });

  const columns = [
    ...ds.columns.slice(0, colIdx),
    ...newCols,
    ...ds.columns.slice(colIdx + 1),
  ];
  const dataset = await createDataset({
    id: ds.id,
    columns,
    rowCount: ds.rowIds.length,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds: ds.rowIds,
  });

  const result: OneHotResult = {
    dataset,
    categories: used,
    outputNames,
  };
  if (highCardinalityWarning !== undefined) {
    result.highCardinalityWarning = highCardinalityWarning;
  }
  return result;
}
