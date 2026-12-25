/**
 * Pivot and melt with explicit index, column, and value fields (scope additions).
 * Pivot: wide form; duplicate (index, column) pairs are an error (no silent agg).
 * Melt: long form from selected value columns.
 */

import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData, StoredColumnType } from "../../dataset/types";
import {
  cloneCell,
  emptyColumnLike,
  keyPart,
  newRowIds,
  placeholder,
  requireColumns,
} from "./helpers";

export interface PivotOptions {
  index: string[];
  columns: string; // single column whose values become new headers
  values: string; // single values column
  /** pivot_table: aggregate the rows of each cell ("none": a repeated cell is an error, as pivot). */
  aggregation?: PivotAggregation;
  /** pivot_table fill_value: replaces every missing cell of the result (with an aggregation). */
  fillValue?: number | null;
}

export type PivotAggregation = "none" | "count" | "sum" | "mean" | "median" | "min" | "max" | "first" | "last";

/** One cell of pivot_table: the aggregate of the present values (count / sum of nothing: 0 / 0). */
function aggregateCell(values: number[], agg: PivotAggregation): number | null {
  if (agg === "count") return values.length;
  if (agg === "sum") return values.reduce((a, b) => a + b, 0);
  if (!values.length) return null;
  if (agg === "first") return values[0]!;
  if (agg === "last") return values[values.length - 1]!;
  if (agg === "min") return Math.min(...values);
  if (agg === "max") return Math.max(...values);
  if (agg === "mean") return values.reduce((a, b) => a + b, 0) / values.length;
  const sorted = [...values].sort((a, b) => a - b);
  const m = sorted.length >> 1;
  return sorted.length % 2 ? sorted[m]! : (sorted[m - 1]! + sorted[m]!) / 2;
}

export interface MeltOptions {
  idVars: string[];
  valueVars: string[];
  varName?: string; // factory "variable"
  valueName?: string; // factory "value"
}

function indexKey(cols: ColumnData[], row: number): string | null {
  const parts: string[] = [];
  for (const c of cols) {
    const p = keyPart(c, row);
    if (p.missing) return null;
    parts.push(`${c.meta.id}=${p.text}`);
  }
  return parts.join("|");
}

export async function pivotWider(
  ds: CanonicalDataset,
  options: PivotOptions,
): Promise<CanonicalDataset> {
  const indexCols = requireColumns(ds, options.index);
  const colCol = requireColumns(ds, [options.columns])[0]!;
  const valCol = requireColumns(ds, [options.values])[0]!;

  // Discover column categories in first-appearance order (F-08 style).
  const colLevels: string[] = [];
  const seenLevel = new Set<string>();
  for (let r = 0; r < ds.rowIds.length; r++) {
    if (!colCol.valid[r]) {
      throw new Error("Pivot column field cannot be missing");
    }
    const level = String(colCol.values[r]);
    if (!seenLevel.has(level)) {
      seenLevel.add(level);
      colLevels.push(level);
    }
  }

  type Cell = { valid: boolean; value: ColumnData["values"][number]; prov: string; rows: number[] };
  const table = new Map<string, { indexRow: number; cells: Map<string, Cell> }>();
  const agg = options.aggregation ?? "none";
  const numericValues = valCol.meta.storedType === "Float" || valCol.meta.storedType === "Integer" || valCol.meta.storedType === "Boolean";
  if (agg !== "none" && agg !== "count" && agg !== "first" && agg !== "last" && !numericValues) {
    throw new Error(`Pivot: "${agg}" needs a numeric values column ("${valCol.meta.name}" is ${valCol.meta.storedType}).`);
  }

  for (let r = 0; r < ds.rowIds.length; r++) {
    const ik = indexKey(indexCols, r);
    if (ik === null) {
      throw new Error("Pivot index fields cannot be missing");
    }
    const level = String(colCol.values[r]);
    let row = table.get(ik);
    if (!row) {
      row = { indexRow: r, cells: new Map() };
      table.set(ik, row);
    }
    if (agg !== "none" && row.cells.has(level)) {
      const c = row.cells.get(level)!;
      c.rows.push(r);
      c.prov += `+${ds.id}:${ds.rowIds[r]}`;
      continue;
    }
    if (row.cells.has(level)) {
      throw new Error(
        `Pivot duplicate for index/column pair (no silent aggregation): ${ik} / ${level}`,
      );
    }
    const cell = cloneCell(valCol, r);
    row.cells.set(level, {
      valid: cell.valid,
      value: cell.value,
      prov: `${ds.id}:${ds.rowIds[r]}`,
      rows: [r],
    });
  }

  const orderedIndex: string[] = [];
  const seenIdx = new Set<string>();
  for (let r = 0; r < ds.rowIds.length; r++) {
    const ik = indexKey(indexCols, r);
    if (ik === null) continue;
    if (!seenIdx.has(ik)) {
      seenIdx.add(ik);
      orderedIndex.push(ik);
    }
  }

  const n = orderedIndex.length;
  const outCols: ColumnData[] = [];

  for (const ic of indexCols) {
    const col = emptyColumnLike(
      { ...ic.meta, id: `pv_idx_${ic.meta.id}` },
      n,
    );
    for (let i = 0; i < n; i++) {
      const srcRow = table.get(orderedIndex[i]!)!.indexRow;
      const cell = cloneCell(ic, srcRow);
      col.valid[i] = cell.valid;
      (col.values as unknown[])[i] = cell.value;
    }
    outCols.push(col);
  }

  const numOf = (r: number): number => {
    const v = valCol.values[r];
    return typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : (v as number);
  };
  for (const level of colLevels) {
    if (agg !== "none") {
      // pivot_table: one aggregate per cell; numeric results are stored as Float.
      const keepType = (agg === "first" || agg === "last") && !numericValues;
      const values: unknown[] = [];
      const valid: boolean[] = [];
      for (let i = 0; i < n; i++) {
        const cell = table.get(orderedIndex[i]!)!.cells.get(level);
        const present = cell ? cell.rows.filter((r) => valCol.valid[r]) : [];
        if (keepType) {
          const pick = agg === "first" ? present[0] : present[present.length - 1];
          values.push(pick === undefined ? placeholder(valCol.meta.storedType) : cloneCell(valCol, pick).value);
          valid.push(pick !== undefined);
          continue;
        }
        let v = cell ? aggregateCell(present.map(numOf), agg) : null;
        if (v !== null && !Number.isFinite(v) && Number.isNaN(v)) v = null;
        if (v === null && options.fillValue !== undefined && options.fillValue !== null) v = options.fillValue;
        values.push(v ?? 0);
        valid.push(v !== null);
      }
      outCols.push({
        meta: { id: `pv_${level}`.replace(/[^a-zA-Z0-9_]/g, "_"), name: level, storedType: keepType ? valCol.meta.storedType : "Float", identifierLike: false },
        valid,
        values: values as ColumnData["values"],
      });
      continue;
    }
    const col: ColumnData = {
      meta: {
        id: `pv_${level}`.replace(/[^a-zA-Z0-9_]/g, "_"),
        name: level,
        storedType: valCol.meta.storedType,
        identifierLike: false,
      },
      valid: Array.from({ length: n }, () => false),
      values: Array.from({ length: n }, () =>
        placeholder(valCol.meta.storedType),
      ) as ColumnData["values"],
    };
    for (let i = 0; i < n; i++) {
      const cell = table.get(orderedIndex[i]!)!.cells.get(level);
      if (!cell) continue;
      col.valid[i] = cell.valid;
      (col.values as unknown[])[i] = cell.value;
    }
    outCols.push(col);
  }

  const rowProvenance = orderedIndex.map((ik) => {
    const row = table.get(ik)!;
    return [...row.cells.values()].map((c) => c.prov).join("+");
  });

  return createDataset({
    id: `${ds.id}__pivot`,
    columns: outCols,
    rowCount: n,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds: newRowIds(n),
    rowProvenance,
  });
}

export async function meltLonger(
  ds: CanonicalDataset,
  options: MeltOptions,
): Promise<CanonicalDataset> {
  const varName = options.varName ?? "variable";
  const valueName = options.valueName ?? "value";
  if (!options.valueVars.length) {
    throw new Error("melt requires explicit valueVars");
  }
  const idCols = requireColumns(ds, options.idVars);
  const valueCols = requireColumns(ds, options.valueVars);

  // All value columns must share a compatible stored type.
  const valueType: StoredColumnType = valueCols[0]!.meta.storedType;
  for (const vc of valueCols) {
    if (vc.meta.storedType !== valueType) {
      throw new Error(
        `melt valueVars must share one stored type; ${vc.meta.name} is ${vc.meta.storedType}, expected ${valueType}`,
      );
    }
  }

  const n = ds.rowIds.length * valueCols.length;
  const outIdCols = idCols.map((c) =>
    emptyColumnLike({ ...c.meta, id: `melt_${c.meta.id}` }, n),
  );
  const varCol: ColumnData = {
    meta: {
      id: "melt_variable",
      name: varName,
      storedType: "Categorical",
      identifierLike: false,
      categories: valueCols.map((c) => c.meta.name),
    },
    valid: Array.from({ length: n }, () => true),
    values: Array.from({ length: n }, () => ""),
  };
  const valOut: ColumnData = {
    meta: {
      id: "melt_value",
      name: valueName,
      storedType: valueType,
      identifierLike: false,
    },
    valid: Array.from({ length: n }, () => false),
    values: Array.from({ length: n }, () =>
      placeholder(valueType),
    ) as ColumnData["values"],
  };

  let o = 0;
  const provenance: string[] = [];
  for (let r = 0; r < ds.rowIds.length; r++) {
    for (const vc of valueCols) {
      for (let i = 0; i < idCols.length; i++) {
        const cell = cloneCell(idCols[i]!, r);
        outIdCols[i]!.valid[o] = cell.valid;
        (outIdCols[i]!.values as unknown[])[o] = cell.value;
      }
      (varCol.values as string[])[o] = vc.meta.name;
      const vcell = cloneCell(vc, r);
      valOut.valid[o] = vcell.valid;
      (valOut.values as unknown[])[o] = vcell.value;
      provenance.push(`${ds.id}:${ds.rowIds[r]}`);
      o++;
    }
  }

  return createDataset({
    id: `${ds.id}__melt`,
    columns: [...outIdCols, varCol, valOut],
    rowCount: n,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds: newRowIds(n),
    rowProvenance: provenance,
  });
}
