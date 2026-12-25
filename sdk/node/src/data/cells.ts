/**
 * Cells and size (SDK Implementation §10): `describeDataset`, `checkCell`, `setCell`.
 * - Rows are 0-based data rows (the header excluded); columns are exact names or 0-based indexes.
 * - `checkCell` gives the stored value (number, text, boolean, ISO date, or null when missing);
 *   with `{ raw: true }`, or for data that needs fixing, the cell's text as written.
 * - `setCell` on a Dataset makes a new version of the same handle: the Fix Dataset "Edit a cell"
 *   step on the raw table, then the table imported again (as No-Code's Fix Dataset). Types follow
 *   that re-import. On a file path, the file is rewritten in its own format with only that field
 *   changed (file-edit.ts). Both return the previous value, as `checkCell` gives it.
 */
import path from "node:path";
import { rawTableOfScan } from "../../../../src/app-core/import";
import { fixSourceOf, runFixCore } from "../../../../src/app-core/fix";
import { rawOf } from "../../../../src/preprocessing/fix/raw-dataset";
import { decodeCsvBytes, detectEncoding } from "../../../../src/preprocessing/import/encoding";
import type { RawTable } from "../../../../src/preprocessing/fix/steps";
import { createDataset } from "../../../../src/dataset/canonical";
import { reconcileRoles } from "../../../../src/workspace/roles";
import { CellIndexError, EncodingError, FixFailedError, OptionError, StaleDatasetError } from "../internal/errors";
import { fileStamp, writeAtomic } from "../runtime/fs";
import { columnIndex, Dataset, setState, stateOf, type DatasetState } from "./dataset";
import type { DatasetLoadOptions } from "./load-options";
import { encodeText, rawRecords, replaceField, type RawLayout } from "./file-edit";
import { cellValue, type CellValue } from "./values";

async function loadPath(file: string, options?: DatasetLoadOptions): Promise<Dataset> {
  if (typeof file !== "string" || !file) throw new OptionError("Give a Dataset or the path of a CSV file.", {});
  return Dataset.load(file, options);
}

const asDataset = async (data: string | Dataset, options?: DatasetLoadOptions) => (data instanceof Dataset ? data : loadPath(data, options));

/** Rows and columns: data rows only (the header, skipped rows, comments and the footer excluded). */
export async function describeDataset(data: string | Dataset, options?: DatasetLoadOptions): Promise<{ rows: number; cols: number }> {
  const s = stateOf(await asDataset(data, options));
  if (s.needsFixing) return { rows: s.needsFixing.raw.rows.length, cols: Math.max(s.needsFixing.raw.columns.length, ...s.needsFixing.raw.rows.map((r) => r.length), 0) };
  return { rows: s.ds.rowIds.length, cols: s.ds.columns.length };
}

/** The fields as written, read with the layout the scan resolved. */
function rawTable(s: DatasetState): RawTable {
  if (s.needsFixing) return s.needsFixing.raw;
  if (s.bytes && s.scanResult) return rawTableOfScan(s.bytes, s.mapped.draft, s.scanResult);
  return rawOf(s.ds);
}

function checkRow(row: unknown, n: number, where: string): number {
  if (typeof row !== "number" || !Number.isInteger(row)) throw new CellIndexError(`${where}: the row is a 0-based integer (got ${JSON.stringify(row)}).`, { row });
  if (row < 0 || row >= n) throw new CellIndexError(`${where}: row ${row} is outside the data (${n} row${n === 1 ? "" : "s"}: 0 to ${n - 1}; the header is not a row).`, { row, n_rows: n });
  return row;
}

function columnOf(names: readonly string[], column: unknown, where: string): number {
  try {
    return columnIndex(names, column as string | number, where);
  } catch (err) {
    if (typeof column === "number") throw new CellIndexError((err as Error).message, { column });
    throw err;
  }
}

function rawCell(t: RawTable, row: number, col: number): string {
  return t.rows[row]?.[col] ?? "";
}

function valueAt(s: DatasetState, row: number, col: number, raw: boolean): CellValue {
  if (raw || s.needsFixing) {
    const t = rawTable(s);
    return rawCell(t, checkRow(row, t.rows.length, "checkCell"), columnOf(t.columns, col, "checkCell"));
  }
  return cellValue(s.ds.columns[col]!, row);
}

/** The value of one cell. */
export async function checkCell(row: number, column: number | string, data: string | Dataset, options: { raw?: boolean } = {}): Promise<CellValue> {
  if (!options || typeof options !== "object" || Object.keys(options).some((k) => k !== "raw")) throw new OptionError('checkCell: the only option is "raw" (true: the text as written).', {});
  const raw = options.raw ?? false;
  if (typeof raw !== "boolean") throw new OptionError('checkCell: "raw" must be true or false.', { option: "raw" });
  const s = stateOf(await asDataset(data));
  if (raw || s.needsFixing) {
    const t = rawTable(s);
    return rawCell(t, checkRow(row, t.rows.length, "checkCell"), columnOf(t.columns, column, "checkCell"));
  }
  const r = checkRow(row, s.ds.rowIds.length, "checkCell");
  return cellValue(s.ds.columns[columnOf(s.ds.columns.map((c) => c.meta.name), column, "checkCell")]!, r);
}

/** Change one cell; returns the previous value. */
export async function setCell(row: number, column: number | string, value: string, data: string | Dataset): Promise<CellValue> {
  if (typeof value !== "string") throw new OptionError(`setCell: the value is a text, as in a CSV file (got ${typeof value}); missing: "".`, { value });
  if (data instanceof Dataset) return setCellOnDataset(row, column, value, data);
  return setCellOnFile(row, column, value, data);
}

async function setCellOnDataset(row: number, column: number | string, value: string, d: Dataset): Promise<CellValue> {
  const s = stateOf(d);
  const table = s.needsFixing ? s.needsFixing.raw : rawOf(s.ds);
  const r = checkRow(row, table.rows.length, "setCell");
  const c = columnOf(table.columns, column, "setCell");
  const previous = valueAt(s, r, c, false);
  const step = { op: "editCell" as const, row: r + 1, column: table.columns[c]!, value };
  const { result, imported } = await runFixCore(table, [step], fixSourceOf(s.bytes ?? undefined), s.ds.id);
  if (!imported.ok) throw new FixFailedError(`setCell: after the change the data still cannot be imported: ${imported.errors.join(" ")} Nothing was changed.`, { reasons: imported.errors, notes: result.notes, steps_applied: [step] });
  // No-Code's Fix Dataset numbering: the next version, or version 1 when the data needed fixing.
  const version = s.needsFixing ? 1 : Math.max(...s.history.map((h) => h.version)) + 1;
  let ds = imported.commit.dataset;
  if (ds.version !== version) ds = await createDataset({ id: s.ds.id, columns: ds.columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version });
  setState(d, {
    ...s,
    ds,
    roles: reconcileRoles(s.roles, ds),
    needsFixing: null,
    scanResult: null,
    resolved: null,
    prep: undefined,
    explorationFit: false,
    history: [...s.history, { version: ds.version, fingerprint: ds.fingerprint, made_by: "setCell" }],
  });
  return previous;
}

async function setCellOnFile(row: number, column: number | string, value: string, file: string): Promise<CellValue> {
  const d = await loadPath(file);
  const s = stateOf(d);
  const bytes = s.bytes!;
  const scan = s.scanResult!;
  const encoding = s.resolved?.encoding ?? (s.mapped.draft.encoding.mode === "manual" && s.mapped.draft.encoding.value ? s.mapped.draft.encoding.value : detectEncoding(bytes).value);
  const decoded = decodeCsvBytes(bytes, encoding);
  if (!decoded.ok) throw new EncodingError(`setCell: ${decoded.reason}`, { encoding });
  const layout: RawLayout = { separator: scan.separator, quoteChar: scan.quoteChar, headerPresent: scan.headerPresent, skipRows: scan.skipRows, skipFooterRows: scan.skipFooterRows, commentPrefix: scan.commentPrefix, trim: scan.trim };
  const rec = rawRecords(decoded.text, layout);
  const r = checkRow(row, rec.rows.length, "setCell");
  const c = columnOf(rec.columns, column, "setCell");
  const previous = s.needsFixing ? rawCell(rec, r, c) : r < s.ds.rowIds.length ? cellValue(s.ds.columns[c]!, r) : rawCell(rec, r, c);
  const text = replaceField(decoded.text, layout, r, c, value);
  const bom = decoded.bomConsumed || encoding === "utf-8-bom";
  const out = encodeText(text, encoding, bom);
  const now = await fileStamp(s.path!);
  if (now.sha256 !== s.stamp!.sha256) throw new StaleDatasetError(`setCell: ${path.basename(file)} changed while it was being edited; nothing was written.`, { path: s.path });
  await writeAtomic(s.path!, out);
  return previous;
}
