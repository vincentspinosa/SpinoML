/**
 * Build numeric design matrices from a canonical dataset for leakage-safe fit.
 * Non-numeric / missing cells are refused at the estimator boundary (no silent impute).
 */

import type { CanonicalDataset, ColumnData } from "../dataset/types";

const EXACT_INT_MAX = 9007199254740992;

export class MatrixBuildError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "MatrixBuildError";
  }
}

function findCol(ds: CanonicalDataset, ref: string): ColumnData {
  const col =
    ds.columns.find((c) => c.meta.id === ref) ??
    ds.columns.find((c) => c.meta.name === ref);
  if (!col) throw new MatrixBuildError(`Unknown column: ${ref}`);
  return col;
}

function cellToNumber(col: ColumnData, row: number): number {
  if (!col.valid[row]) {
    throw new MatrixBuildError(
      `Missing value in column ${col.meta.name} at row ${row} — impute explicitly before training`,
    );
  }
  const t = col.meta.storedType;
  if (t === "Float") return col.values[row] as number;
  if (t === "Integer") {
    const v = col.values[row] as bigint;
    if (v < -BigInt(EXACT_INT_MAX) || v > BigInt(EXACT_INT_MAX)) {
      throw new MatrixBuildError(
        `Integer ${col.meta.name} exceeds exact binary64 range (F-03)`,
      );
    }
    return Number(v);
  }
  if (t === "Boolean") return (col.values[row] as boolean) ? 1 : 0;
  throw new MatrixBuildError(
    `Column ${col.meta.name} type ${t} is not numeric — encode before training`,
  );
}

export function isNumericColumn(col: ColumnData): boolean {
  return (
    col.meta.storedType === "Float" ||
    col.meta.storedType === "Integer" ||
    col.meta.storedType === "Boolean"
  );
}

/** Row-major X (nRows × nFeatures) and y for the given row indices. */
export function buildXY(
  ds: CanonicalDataset,
  featureRefs: string[],
  targetRef: string,
  rowIndices: number[],
): { X: number[]; y: number[]; nFeatures: number; featureNames: string[] } {
  if (featureRefs.length < 1) {
    throw new MatrixBuildError("Select at least one feature column");
  }
  const features = featureRefs.map((r) => findCol(ds, r));
  const target = findCol(ds, targetRef);
  for (const c of features) {
    if (!isNumericColumn(c)) {
      throw new MatrixBuildError(`Feature ${c.meta.name} is not numeric`);
    }
  }
  if (!isNumericColumn(target) && target.meta.storedType !== "Categorical") {
    // Allow categorical targets for classification (encoded as category index)
    throw new MatrixBuildError(
      `Target ${target.meta.name} must be numeric or categorical`,
    );
  }

  const nFeatures = features.length;
  const X: number[] = [];
  const y: number[] = [];

  for (const row of rowIndices) {
    if (!Number.isInteger(row) || row < 0 || row >= ds.rowIds.length) {
      throw new MatrixBuildError(`Row index out of range: ${row}`);
    }
    for (const c of features) X.push(cellToNumber(c, row));
    if (isNumericColumn(target)) {
      y.push(cellToNumber(target, row));
    } else {
      // Categorical: use category index from meta.categories
      if (!target.valid[row]) {
        throw new MatrixBuildError(
          `Missing target in ${target.meta.name} at row ${row}`,
        );
      }
      const label = String(target.values[row]);
      const cats = target.meta.categories;
      if (!cats || cats.length < 1) {
        throw new MatrixBuildError(
          `Categorical target ${target.meta.name} has no category order`,
        );
      }
      const idx = cats.indexOf(label);
      if (idx < 0) {
        throw new MatrixBuildError(`Unknown category "${label}" in target`);
      }
      y.push(idx);
    }
  }

  return {
    X,
    y,
    nFeatures,
    featureNames: features.map((c) => c.meta.name),
  };
}

export function uniqueSortedLabels(y: number[]): number[] {
  return Array.from(new Set(y.map((v) => Math.trunc(v)))).sort((a, b) => a - b);
}

/** Features only (for predict-from-bundle). */
export function buildX(
  ds: CanonicalDataset,
  featureRefs: string[],
  rowIndices: number[],
): { X: number[]; nFeatures: number; featureNames: string[] } {
  if (featureRefs.length < 1) {
    throw new MatrixBuildError("Select at least one feature column");
  }
  const features = featureRefs.map((r) => findCol(ds, r));
  for (const c of features) {
    if (!isNumericColumn(c)) {
      throw new MatrixBuildError(`Feature ${c.meta.name} is not numeric`);
    }
  }
  const nFeatures = features.length;
  const X: number[] = [];
  for (const row of rowIndices) {
    if (!Number.isInteger(row) || row < 0 || row >= ds.rowIds.length) {
      throw new MatrixBuildError(`Row index out of range: ${row}`);
    }
    for (const c of features) X.push(cellToNumber(c, row));
  }
  return {
    X,
    nFeatures,
    featureNames: features.map((c) => c.meta.name),
  };
}
