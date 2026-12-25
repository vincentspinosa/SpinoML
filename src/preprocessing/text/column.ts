/**
 * Apply P-19 text-derived ops to Text or Categorical columns on a dataset.
 */

import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import {
  textLength,
  textMissingFlag,
  textEquals,
  textInList,
  textStartsWith,
  textEndsWith,
  textContains,
  textTrim,
  textLower,
  textUpper,
  textSplitPart,
  type TextSeries,
} from "./derive";

function extractTextColumn(col: ColumnData): TextSeries {
  if (col.meta.storedType !== "Text" && col.meta.storedType !== "Categorical") {
    throw new Error(
      `Column ${col.meta.name} type ${col.meta.storedType} is not Text/Categorical for P-19`,
    );
  }
  return {
    values: col.values as string[],
    valid: [...col.valid],
  };
}

function newColId(base: string, suffix: string): string {
  return `${base}__${suffix}`;
}

async function appendColumn(
  ds: CanonicalDataset,
  column: ColumnData,
): Promise<CanonicalDataset> {
  return createDataset({
    id: ds.id,
    columns: [...ds.columns, column],
    rowCount: ds.rowIds.length,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds: ds.rowIds,
  });
}

async function replaceColumn(
  ds: CanonicalDataset,
  columnId: string,
  next: ColumnData,
): Promise<CanonicalDataset> {
  const columns = ds.columns.map((c) => (c.meta.id === columnId ? next : c));
  return createDataset({
    id: ds.id,
    columns,
    rowCount: ds.rowIds.length,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds: ds.rowIds,
  });
}

export async function deriveTextLength(
  ds: CanonicalDataset,
  columnId: string,
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const series = extractTextColumn(col);
  const out = textLength(series);
  const name = options.outName ?? `${col.meta.name}_length`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "length"),
      name,
      storedType: "Float",
      inferenceLabel: "Numeric",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function deriveTextMissingFlag(
  ds: CanonicalDataset,
  columnId: string,
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const series = extractTextColumn(col);
  const out = textMissingFlag(series);
  const name = options.outName ?? `${col.meta.name}_missing`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "missing_flag"),
      name,
      storedType: "Boolean",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function deriveTextEquals(
  ds: CanonicalDataset,
  columnId: string,
  target: string,
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textEquals(extractTextColumn(col), target);
  const name = options.outName ?? `${col.meta.name}_eq`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "equals"),
      name,
      storedType: "Boolean",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function deriveTextInList(
  ds: CanonicalDataset,
  columnId: string,
  list: string[],
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textInList(extractTextColumn(col), list);
  const name = options.outName ?? `${col.meta.name}_in_list`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "in_list"),
      name,
      storedType: "Boolean",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function deriveTextPrefix(
  ds: CanonicalDataset,
  columnId: string,
  prefix: string,
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textStartsWith(extractTextColumn(col), prefix);
  const name = options.outName ?? `${col.meta.name}_prefix`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "prefix"),
      name,
      storedType: "Boolean",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function deriveTextSuffix(
  ds: CanonicalDataset,
  columnId: string,
  suffix: string,
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textEndsWith(extractTextColumn(col), suffix);
  const name = options.outName ?? `${col.meta.name}_suffix`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "suffix"),
      name,
      storedType: "Boolean",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function deriveTextContains(
  ds: CanonicalDataset,
  columnId: string,
  needle: string,
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textContains(extractTextColumn(col), needle);
  const name = options.outName ?? `${col.meta.name}_contains`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "contains"),
      name,
      storedType: "Boolean",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function applyTextTrim(
  ds: CanonicalDataset,
  columnId: string,
  options: { inplace?: boolean; outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textTrim(extractTextColumn(col));
  if (options.inplace) {
    return replaceColumn(ds, columnId, {
      meta: { ...col.meta, storedType: "Text", inferenceLabel: "Text" },
      valid: out.valid,
      values: out.values,
    });
  }
  const name = options.outName ?? `${col.meta.name}_trim`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "trim"),
      name,
      storedType: "Text",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function applyTextLower(
  ds: CanonicalDataset,
  columnId: string,
  options: { inplace?: boolean; outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textLower(extractTextColumn(col));
  if (options.inplace) {
    return replaceColumn(ds, columnId, {
      meta: { ...col.meta, storedType: "Text", inferenceLabel: "Text" },
      valid: out.valid,
      values: out.values,
    });
  }
  const name = options.outName ?? `${col.meta.name}_lower`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "lower"),
      name,
      storedType: "Text",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function applyTextUpper(
  ds: CanonicalDataset,
  columnId: string,
  options: { inplace?: boolean; outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textUpper(extractTextColumn(col));
  if (options.inplace) {
    return replaceColumn(ds, columnId, {
      meta: { ...col.meta, storedType: "Text", inferenceLabel: "Text" },
      valid: out.valid,
      values: out.values,
    });
  }
  const name = options.outName ?? `${col.meta.name}_upper`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, "upper"),
      name,
      storedType: "Text",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}

export async function deriveTextSplitPart(
  ds: CanonicalDataset,
  columnId: string,
  delimiter: string,
  partIndex1Based: number,
  options: { outName?: string } = {},
): Promise<CanonicalDataset> {
  const col = ds.columns.find((c) => c.meta.id === columnId);
  if (!col) throw new Error(`Unknown column id: ${columnId}`);
  const out = textSplitPart(
    extractTextColumn(col),
    delimiter,
    partIndex1Based,
  );
  const name =
    options.outName ?? `${col.meta.name}_part${partIndex1Based}`;
  return appendColumn(ds, {
    meta: {
      id: newColId(columnId, `split_part_${partIndex1Based}`),
      name,
      storedType: "Text",
      identifierLike: false,
    },
    valid: out.valid,
    values: out.values,
  });
}
