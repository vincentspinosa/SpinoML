/**
 * Build numeric design matrices from a canonical dataset for leakage-safe fit.
 * Non-numeric / missing cells are refused at the estimator boundary (no silent impute).
 */

import { needRoom } from "../core/room";
import { isLong, longNumbers, type CanonicalDataset, type ColumnData } from "../dataset/types";

/** The columns that are not numbers, and what to do. `when`: "" before a training, "after the script" when the script left them. */
export function numbersNeeded(names: string[], when: "" | "after the script" = ""): string {
  const many = names.length > 1;
  const it = many ? "them" : "it";
  const how = when ? `Add a step that turns ${it} into numbers (for example one_hot)` : `Turn ${it} into numbers first (for example with oneHot)`;
  return `The models need numbers: ${names.map((n) => `“${n}”`).join(", ")} ${many ? "are" : "is"} not numeric${when ? ` ${when}` : ""}. ${how}, or leave ${it} out: features: { exclude: [${names.slice(0, 3).map((n) => JSON.stringify(n)).join(", ")}${names.length > 3 ? ", …" : ""}] }.`;
}

export class MatrixBuildError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "MatrixBuildError";
  }
}

function findCol(ds: CanonicalDataset, ref: string, by: "id" | "name"): ColumnData {
  const col = ds.columns.find((c) => c.meta[by] === ref);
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
    if (isLong(v)) throw new MatrixBuildError(longNumbers(col.meta.name));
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

/** Features only: by column id (a training), or by name (a model on new rows, whose ids are their own). */
export function buildX(
  ds: CanonicalDataset,
  featureRefs: string[],
  rowIndices: number[],
  by: "id" | "name" = "id",
): { X: number[]; nFeatures: number; featureNames: string[] } {
  if (featureRefs.length < 1) {
    throw new MatrixBuildError("Select at least one feature column");
  }
  const features = featureRefs.map((r) => findCol(ds, r, by));
  const texts = features.filter((c) => !isNumericColumn(c)).map((c) => c.meta.name);
  if (texts.length) throw new MatrixBuildError(numbersNeeded(texts, "after the script"));
  const nFeatures = features.length;
  needRoom(12 * nFeatures * rowIndices.length); // A list that grows takes half more.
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
