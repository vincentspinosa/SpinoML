/**
 * Apply Wasm numeric preprocessing to a Float/Integer column and return a
 * new dataset version. Integer columns are promoted to Float at the boundary
 * only when every value is within the exact binary64 integer range (F-03).
 */

import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import * as pre from "../../engine/preprocess-api";

const EXACT_INT_MAX = 9007199254740992; // 2^53

function extractFloatColumn(
  col: ColumnData,
): { values: number[]; valid: boolean[] } {
  const values: number[] = [];
  const valid = [...col.valid];
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) {
      values.push(0);
      continue;
    }
    if (col.meta.storedType === "Float") {
      values.push(col.values[i] as number);
    } else if (col.meta.storedType === "Integer") {
      const v = col.values[i] as bigint;
      if (v < -BigInt(EXACT_INT_MAX) || v > BigInt(EXACT_INT_MAX)) {
        throw new Error(
          `Integer column ${col.meta.name} exceeds exact binary64 range; convert or exclude before numeric preprocess (F-03)`,
        );
      }
      values.push(Number(v));
    } else if (col.meta.storedType === "Boolean") {
      values.push(col.values[i] ? 1 : 0);
    } else {
      throw new Error(
        `Column ${col.meta.name} type ${col.meta.storedType} is not numeric for this operation`,
      );
    }
  }
  return { values, valid };
}

async function replaceFloatColumn(
  ds: CanonicalDataset,
  columnId: string,
  values: number[],
  valid: boolean[],
  extraColumns: ColumnData[] = [],
): Promise<CanonicalDataset> {
  const columns = ds.columns.flatMap((c) => {
    if (c.meta.id !== columnId) return [c];
    const updated: ColumnData = {
      meta: {
        ...c.meta,
        storedType: "Float",
        inferenceLabel: "Numeric",
      },
      valid,
      values,
    };
    return [updated, ...extraColumns];
  });
  return createDataset({
    id: ds.id,
    columns,
    rowCount: ds.rowIds.length,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds: ds.rowIds,
  });
}

export async function applyStandardScale(
  exports: EngineExports,
  ds: CanonicalDataset,
  columnId: string,
): Promise<{ dataset: CanonicalDataset; constant: boolean }> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column ${columnId}`);
  const { values, valid } = extractFloatColumn(col);
  const fit = pre.fitStandard(exports, values, valid);
  const out = pre.transformCenterScale(
    exports,
    values,
    valid,
    fit.params[0]!,
    fit.params[1]!,
  );
  return {
    dataset: await replaceFloatColumn(ds, columnId, out.values, out.valid),
    constant: fit.constant,
  };
}

export async function applyMinMax(
  exports: EngineExports,
  ds: CanonicalDataset,
  columnId: string,
  range: "[0,1]" | "[-1,1]",
): Promise<{ dataset: CanonicalDataset; constant: boolean }> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column ${columnId}`);
  const { values, valid } = extractFloatColumn(col);
  const fit = pre.fitMinMax(exports, values, valid);
  const [lo, hi] = range === "[0,1]" ? [0, 1] : [-1, 1];
  const out = pre.transformMinMax(
    exports,
    values,
    valid,
    fit.params[0]!,
    fit.params[1]!,
    lo,
    hi,
  );
  return {
    dataset: await replaceFloatColumn(ds, columnId, out.values, out.valid),
    constant: fit.constant,
  };
}

export async function applyImputeMean(
  exports: EngineExports,
  ds: CanonicalDataset,
  columnId: string,
  withIndicator = true,
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column ${columnId}`);
  const { values, valid } = extractFloatColumn(col);
  const fill = pre.fitImputeStat(exports, values, valid, "mean");
  const out = pre.transformImpute(exports, values, valid, fill);
  const extra: ColumnData[] = [];
  if (withIndicator) {
    extra.push({
      meta: {
        id: `${col.meta.id}_miss`,
        name: `${col.meta.name}_missing`,
        storedType: "Float",
        identifierLike: false,
      },
      valid: Array.from({ length: out.indicator.length }, () => true),
      values: out.indicator.map((v) => (v ? 1 : 0)),
    });
  }
  return replaceFloatColumn(ds, columnId, out.values, out.valid, extra);
}
