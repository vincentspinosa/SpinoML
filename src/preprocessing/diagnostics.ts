/**
 * P-35 preprocessing diagnostics — before/after stage identity.
 * States that a visual change does not prove the operation was appropriate.
 */

import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import {
  isNumericProfileType,
  profileNumericColumn,
} from "../profiling/profile";
import type { NumericProfile } from "../profiling/types";

export const P35_WARNING =
  "A visual change does not prove the operation was appropriate (P-35).";

export interface StageSnapshot {
  rowCount: number;
  columnCount: number;
  missingTotal: number;
  missingByColumn: Record<string, number>;
  /** Inf / −Inf counts in numeric columns (invalid, not missing). */
  infCount: number;
  columnNames: string[];
}

export interface ChangedColumnSummary {
  columnName: string;
  before: NumericProfile | null;
  after: NumericProfile | null;
}

export interface PrepDiagnostic {
  stageLabel: string;
  operationLabel: string;
  before: StageSnapshot;
  after: StageSnapshot;
  featuresAdded: string[];
  featuresRemoved: string[];
  changedNumeric: ChangedColumnSummary[];
  /** Rows removed / added (after − before). */
  deltaRows: number;
  deltaColumns: number;
  deltaMissing: number;
  warning: typeof P35_WARNING;
}

function missingCount(col: ColumnData): number {
  let n = 0;
  for (const v of col.valid) if (!v) n++;
  return n;
}

function infCount(col: ColumnData): number {
  if (!isNumericProfileType(col)) return 0;
  let n = 0;
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) continue;
    const v = col.values[i];
    const num =
      typeof v === "number"
        ? v
        : typeof v === "bigint"
          ? Number(v)
          : typeof v === "boolean"
            ? v
              ? 1
              : 0
            : NaN;
    if (num === Infinity || num === -Infinity) n++;
  }
  return n;
}

export function snapshotStage(ds: CanonicalDataset): StageSnapshot {
  const missingByColumn: Record<string, number> = {};
  let missingTotal = 0;
  let inf = 0;
  for (const col of ds.columns) {
    const m = missingCount(col);
    missingByColumn[col.meta.name] = m;
    missingTotal += m;
    inf += infCount(col);
  }
  return {
    rowCount: ds.rowIds.length,
    columnCount: ds.columns.length,
    missingTotal,
    missingByColumn,
    infCount: inf,
    columnNames: ds.columns.map((c) => c.meta.name),
  };
}

/**
 * Build P-35 diagnostic comparing two dataset versions around a preprocess op.
 */
export function buildPrepDiagnostic(
  exports: EngineExports,
  beforeDs: CanonicalDataset,
  afterDs: CanonicalDataset,
  options: {
    stageLabel?: string;
    operationLabel: string;
  },
): PrepDiagnostic {
  const before = snapshotStage(beforeDs);
  const after = snapshotStage(afterDs);
  const beforeNames = new Set(before.columnNames);
  const afterNames = new Set(after.columnNames);
  const featuresAdded = after.columnNames.filter((n) => !beforeNames.has(n));
  const featuresRemoved = before.columnNames.filter((n) => !afterNames.has(n));

  const shared = after.columnNames.filter((n) => beforeNames.has(n));
  const changedNumeric: ChangedColumnSummary[] = [];
  for (const name of shared) {
    const bCol = beforeDs.columns.find((c) => c.meta.name === name)!;
    const aCol = afterDs.columns.find((c) => c.meta.name === name)!;
    if (!isNumericProfileType(bCol) && !isNumericProfileType(aCol)) continue;
    const bProf = isNumericProfileType(bCol)
      ? profileNumericColumn(exports, bCol)
      : null;
    const aProf = isNumericProfileType(aCol)
      ? profileNumericColumn(exports, aCol)
      : null;
    const changed =
      before.missingByColumn[name] !== after.missingByColumn[name] ||
      bProf?.mean !== aProf?.mean ||
      bProf?.sampleStd !== aProf?.sampleStd ||
      bProf?.min !== aProf?.min ||
      bProf?.max !== aProf?.max ||
      bCol.meta.storedType !== aCol.meta.storedType;
    if (changed) {
      changedNumeric.push({
        columnName: name,
        before: bProf,
        after: aProf,
      });
    }
  }

  return {
    stageLabel: options.stageLabel ?? `preprocess:${options.operationLabel}`,
    operationLabel: options.operationLabel,
    before,
    after,
    featuresAdded,
    featuresRemoved,
    changedNumeric,
    deltaRows: after.rowCount - before.rowCount,
    deltaColumns: after.columnCount - before.columnCount,
    deltaMissing: after.missingTotal - before.missingTotal,
    warning: P35_WARNING,
  };
}

export function formatPrepDiagnostic(d: PrepDiagnostic): string {
  const lines: string[] = [
    `P-35 diagnostics — stage: ${d.stageLabel}`,
    `operation: ${d.operationLabel}`,
    `rows: ${d.before.rowCount} → ${d.after.rowCount} (Δ ${d.deltaRows})`,
    `columns: ${d.before.columnCount} → ${d.after.columnCount} (Δ ${d.deltaColumns})`,
    `missing cells: ${d.before.missingTotal} → ${d.after.missingTotal} (Δ ${d.deltaMissing})`,
    `inf (±) counts: ${d.before.infCount} → ${d.after.infCount}`,
  ];
  if (d.featuresAdded.length) {
    lines.push(`features added: ${d.featuresAdded.join(", ")}`);
  }
  if (d.featuresRemoved.length) {
    lines.push(`features removed: ${d.featuresRemoved.join(", ")}`);
  }
  for (const c of d.changedNumeric.slice(0, 12)) {
    const b = c.before;
    const a = c.after;
    lines.push(
      `  ${c.columnName}: mean ${fmt(b?.mean)}→${fmt(a?.mean)}; ` +
        `std ${fmt(b?.sampleStd)}→${fmt(a?.sampleStd)}; ` +
        `missing ${b?.missingCount ?? "—"}→${a?.missingCount ?? "—"}`,
    );
  }
  if (d.changedNumeric.length > 12) {
    lines.push(`  … ${d.changedNumeric.length - 12} more changed numeric columns`);
  }
  lines.push(d.warning);
  return lines.join("\n");
}

function fmt(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return v.toPrecision(6);
}
