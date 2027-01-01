/**
 * `Dataset`: a dataset read by `readFile` (detections, type inference, overrides and
 * policies), with its column roles and its versions. A file whose fields can be read but not typed needs fixing:
 * only fixData, describeDataset and printDataset (raw text)
 * accept it.
 */
import { readZipTables } from "../internal/files";
import path from "node:path";
import { checkRoom, writeText } from "../runtime/memory";
import { datasetNames } from "../runtime/shared";
import { readFile, refuseTooLong } from "./read-table";
import { rawTableOfScan, TUTORIAL_FILE_NAME, datasetIdOf, type ScanLayout } from "../../../src/workflow/import";
import { textDataset } from "../../../src/preprocessing/fix/raw-dataset";
import type { RawTable } from "../../../src/preprocessing/fix/steps";
import { FACTORY_MISSING_TOKENS } from "../../../src/preprocessing/import/defaults";
import type { ResolvedImportSettings } from "../../../src/preprocessing/import/settings";
import { csvExportProblems, datasetToCsv, DEFAULT_CSV_EXPORT, schemaDiff, type CsvExportOptions } from "../../../src/dataset/csv-export";
import type { CanonicalDataset, StoredColumnType } from "../../../src/dataset/types";
import { defaultRoles, ROLES, SINGLE_COLUMN_ROLES, type Role, type RoleMap } from "../../../src/dataset/roles";
import { changedBy, type VersionPrep } from "../../../src/pipeline/lineage";
import { ColumnNotFoundError, ColumnTypeError, CsvError, DatasetNeedsFixingError, EncodingError, FileError, OptionError, UnsupportedFormatError } from "../internal/errors";
import { closest, unknownNames } from "../internal/options";
import { resolveRowSelection, type RowSelection } from "../models/row-selection";
import { loadEngine } from "../runtime/engine";
import { fileStamp, isStale, outputPaths, readBytes, writeAtomic, type FileStamp } from "../runtime/fs";
import { mapLoadOptions, type ColumnTypeOption, type DatasetLoadOptions, type MappedLoadOptions } from "./load-options";
import { MISSING_TOKEN, rowsToCsv, type Row } from "./rows";
import { cellValue, type CellValue } from "./values";
import { shownAs } from "../internal/shown";
import { checkCorrMethod, correlationsOf, profileOf, type CorrelationResult, type DatasetProfile } from "./profile";

export interface DatasetColumn {
  name: string;
  type: StoredColumnType;
  role: Role;
  missing: number;
}

export interface DatasetVersion {
  version: number;
  fingerprint: string;
  /** What made this version: null for the import, otherwise the operation (for example the name of a Fix script). */
  madeBy: string | null;
}

export interface SchemaDiffResult {
  onlyA: string[];
  onlyB: string[];
  typeChanged: Array<{ name: string; a: string; b: string }>;
  same: string[];
  rowsA: number;
  rowsB: number;
}

export interface CsvOptions {
  separator?: "," | ";" | "\t" | "|";
  decimal?: "." | ",";
  naToken?: string;
  includeRowIds?: boolean;
  bom?: boolean;
  lineEnding?: "\n" | "\r\n";
}

/** Everything a handle holds (shared with the other data modules, not public). */
export interface DatasetState {
  ds: CanonicalDataset;
  roles: RoleMap;
  name: string;
  fileName: string | null;
  path: string | null;
  stamp: FileStamp | null;
  /** The bytes that `of` was read from: `fixData` starts from the cells as written. */
  source?: { bytes: Uint8Array; of: CanonicalDataset };
  options: unknown;
  /** Rows given as objects, or another handle made by fixData: how the source was read is not how these data are. */
  ownReading?: false;
  /** How the steps of fixData read the cells of the file. */
  repair?: Repair;
  mapped: MappedLoadOptions;
  /** How the file was read. Not its cells: the typed columns hold the data, and `source` the bytes. */
  scanResult: ScanLayout | null;
  resolved: ResolvedImportSettings | null;
  scan: Record<string, unknown> | null;
  needsFixing: { stage: "decode" | "commit"; reasons: string[]; raw: RawTable } | null;
  history: DatasetVersion[];
  parent: Dataset | null;
  loadedAt: string;
  /** How this version was made from the data as imported (script runs). */
  prep?: VersionPrep | undefined;
  /** A step learned from every row (no split): not for evaluation. */
  explorationFit?: boolean;
  /** What the steps of the script said while running ("filter_rows: 3 row(s)…"). */
  runWarnings?: string[];
}

const STATE = new WeakMap<Dataset, DatasetState>();
/** The rows given by `rows()` of a dataset that steps prepared, with their number there: `predict` must not prepare them again. */
const PREPARED_ROWS = new WeakMap<object, { from: Dataset; row: number }>();
/** The prepared dataset that these rows come from (null: another origin, or several). @internal */
export function preparedOrigin(rows: readonly unknown[]): Dataset | null {
  const from = new Set(rows.map((r) => (r && typeof r === "object" ? (PREPARED_ROWS.get(r)?.from ?? null) : null)));
  return from.size === 1 ? [...from][0]! : null;
}

/** A dataset made from the rows of a prepared one keeps its preparation, as long as nobody changed them (a column can be left out). */
function prepOfRows(rows: ReadonlyArray<Row>): Pick<DatasetState, "prep" | "explorationFit"> {
  const origin = preparedOrigin(rows);
  if (!origin) return {};
  const { ds, prep, explorationFit = false } = stateOf(origin);
  const kept = ds.columns.filter((c) => c.meta.name in rows[0]!);
  const text = (v: unknown) => (v instanceof Date ? v.getTime() : v);
  const same = rows.every((r) => Object.keys(r).length === kept.length && kept.every((c) => text(r[c.meta.name]) === text(cellValue(c, PREPARED_ROWS.get(r)!.row))));
  if (same || !prep) return { prep, explorationFit };
  const learned = prep.kind === "fitted" ? { ops: changedBy(prep.fitted), run: prep.key } : prep.learned;
  return { prep: { kind: "unknown", reason: "its rows come from a prepared dataset, and were changed since", ...(learned ? { learned } : {}) }, explorationFit };
}
/** @internal */
export function stateOf(d: Dataset): DatasetState {
  const s = STATE.get(d);
  if (!s) throw new OptionError("Not a Dataset handle (use Dataset.load, Dataset.fromText or Dataset.tutorial).", {});
  return s;
}
/** @internal */
export function setState(d: Dataset, s: DatasetState): void {
  STATE.set(d, s);
}
/** @internal A handle for a state (the class constructor is not public). */
export function handleOf(s: DatasetState): Dataset {
  const d = Object.create(Dataset.prototype) as Dataset;
  STATE.set(d, s);
  datasetNames.set(s.ds, s.name);
  return d;
}

/** A handle on rows made in memory (a prediction's). */
export function datasetOfRows(ds: CanonicalDataset): Dataset {
  return handleOf({ ds, roles: defaultRoles(ds), name: "rows", fileName: null, path: null, stamp: null, options: undefined, mapped: mapLoadOptions(undefined), scanResult: null, resolved: null, scan: null, needsFixing: null, history: [{ version: ds.version, fingerprint: ds.fingerprint, madeBy: null }], parent: null, loadedAt: new Date().toISOString() });
}

/** Throws DatasetNeedsFixingError when the dataset could not be imported. */
export function requireImported(d: Dataset, action: string): DatasetState {
  const s = stateOf(d);
  if (s.needsFixing) {
    throw new DatasetNeedsFixingError(`“${s.name}” needs fixing first (fixData): ${action} needs an imported dataset. Reasons: ${s.needsFixing.reasons.join(" ")}`, { dataset: s.name, stage: s.needsFixing.stage, reasons: s.needsFixing.reasons });
  }
  return s;
}

/** A column given by exact name or 0-based index. */
export function columnIndex(names: readonly string[], column: string | number, where: string): number {
  if (typeof column === "number") {
    if (!Number.isInteger(column) || column < 0 || column >= names.length) throw new ColumnNotFoundError(`${where}: column index ${column} is outside the dataset (${names.length} columns: 0 to ${names.length - 1}).`, { column });
    return column;
  }
  if (typeof column !== "string") throw new ColumnNotFoundError(`${where}: a column is a name or a 0-based index.`, { column: String(column) });
  const i = names.indexOf(column);
  if (i < 0) {
    const s = closest(column, names);
    throw new ColumnNotFoundError(`${where}: no column "${column}"${s.length ? ` (did you mean ${s.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { column, suggestions: s });
  }
  return i;
}


const startsWith = (b: Uint8Array, ...x: number[]) => x.every((v, i) => b[i] === v);

/** A file that is plainly not a CSV: said at once, with what to do. */
function refuseOtherFormats(bytes: Uint8Array, src: { name: string; path: string | null }): void {
  const no = (what: string, todo: string) => new UnsupportedFormatError(`${src.name} ${what}, and SpinoML reads CSV files. ${todo}`, { path: src.path ?? src.name });
  if (startsWith(bytes, 0x50, 0x4b, 3, 4)) {
    const names = new TextDecoder("latin1").decode(bytes.subarray(0, 4096));
    if (/\.xlsx$/i.test(src.name) || /\[Content_Types\]\.xml|xl\//.test(names)) throw no("is an Excel file", "Save it as CSV from Excel (one file per sheet), then load the CSV.");
    if (/\.ods$/i.test(src.name)) throw no("is a LibreOffice file", "Save it as CSV, then load the CSV.");
    throw no("is a ZIP file", "Use Dataset.loadZip to read the CSV files it holds.");
  }
  if (startsWith(bytes, 0xd0, 0xcf, 0x11, 0xe0)) throw no("is an old Excel file (.xls)", "Save it as CSV, then load the CSV.");
  if (startsWith(bytes, 0x1f, 0x8b)) throw no("is compressed (gzip)", "Uncompress it first, for example with gunzipSync of node:zlib, then use Dataset.fromBuffer.");
  if (startsWith(bytes, 0x50, 0x41, 0x52, 0x31)) throw no("is a Parquet file", "Export it as CSV first.");
  if (startsWith(bytes, 0x25, 0x50, 0x44, 0x46)) throw no("is a PDF", "Copy its table to a CSV file first.");
  const head = new TextDecoder().decode(bytes.subarray(0, 200)).replace(/^\ufeff/, "").trimStart();
  if (/^(\[\s*)?\{\s*("[^"]*"\s*:|\})/.test(head)) throw no("is JSON", "Parse it, and give its rows: Dataset.fromRows(JSON.parse(text)).");
  if (/^<(!doctype|html|\?xml)/i.test(head)) throw no("is a web page or an XML file", "It may be an error page downloaded in place of the data: open it to check.");
}

/** Bytes → a handle: a file is read and typed. */
export async function datasetFromBytes(bytes: Uint8Array, options: unknown, src: { name: string; fileName: string | null; path: string | null; stamp: FileStamp | null }, extraKeys: readonly string[] = []): Promise<Dataset> {
  const mapped = mapLoadOptions(options, extraKeys);
  refuseOtherFormats(bytes, src);
  await loadEngine();
  const id = datasetIdOf(src.fileName ?? src.name);
  const out = await readFile(bytes, mapped, id, src.name);
  const { missing, layout } = out;
  if (missing.length && out.ok && layout) {
    const names = layout.columnNames;
    throw new ColumnNotFoundError(`Dataset.load: "columns" names ${missing.map((m) => `"${m}"`).join(", ")}, not in the file (columns: ${names.join(", ")}).`, { column: missing[0]!, suggestions: closest(missing[0]!, names) });
  }
  if (layout) {
    // An option given for a column that isn't in the file is a mistake, not a detail.
    const names = layout.columnNames;
    const { settings } = mapped;
    const byColumn = { columnMissingTokens: settings.columnMissingTokens, columnBooleanTokens: settings.columnBooleanTokens, numericAffixes: typeof settings.numericAffixes === "object" ? settings.numericAffixes : undefined, columnDateFormats: settings.columnDateFormats, "numericPolicy.columns": mapped.numeric.columns };
    for (const [option, given] of Object.entries(byColumn)) for (const name of Object.keys(given ?? {})) columnIndex(names, name, `Dataset.load, ${option}`);
  }
  const base: Omit<DatasetState, "ds" | "roles" | "scanResult" | "resolved" | "scan" | "needsFixing" | "history"> = {
    name: src.name,
    fileName: src.fileName,
    path: src.path,
    stamp: src.stamp,
    options,
    mapped,
    parent: null,
    loadedAt: new Date().toISOString(),
  };
  if (!out.ok) {
    if (out.stage === "decode") throw new EncodingError(`${src.name}: ${out.errors.join(" ")}`, { reasons: out.errors, file: src.path });
    if (out.stage !== "commit" || !layout) throw new CsvError(`${src.name}: ${out.errors.join(" ")}`, { reasons: out.errors, file: src.path });
    // Read but not typed: "Needs fixing", with the fields as written.
    checkRoom(src.name, "asWritten", layout.rowCount * layout.columnNames.length);
    const raw = rawTableOfScan(bytes, mapped.settings, layout);
    const ds = await textDataset(raw, id);
    return handleOf({ ...base, ds, roles: defaultRoles(ds), scanResult: layout, resolved: null, scan: null, needsFixing: { stage: "commit", reasons: out.errors, raw }, history: [{ version: ds.version, fingerprint: ds.fingerprint, madeBy: null }] });
  }
  const final = out.final;
  if (!final || !final.ok) {
    const failing = final && !final.ok ? final.failingRows ?? {} : {};
    const errors = final && !final.ok ? final.errors : ["The import did not complete."];
    throw new ColumnTypeError(`${src.name}: ${errors.join(" ")}${Object.keys(failing).length ? " Give convertFailuresToMissing: true to make those values missing." : ""}`, { reasons: errors, failingRows: failing });
  }
  const ds = final.dataset;
  const roles = rolesFromOptions(ds, defaultRoles(ds), mapped, "Dataset.load");
  const scan = structuredClone({ detections: out.detections, inferences: final.inferences, warnings: final.warnings, resolvedSettings: out.resolved }) as Record<string, unknown>;
  return handleOf({ ...base, ds, source: { bytes, of: ds }, roles, scanResult: layout, resolved: out.resolved, scan, needsFixing: null, history: [{ version: ds.version, fingerprint: ds.fingerprint, madeBy: null }] });
}

function rolesFromOptions(ds: CanonicalDataset, start: RoleMap, mapped: Pick<MappedLoadOptions, "roles" | "target" | "idColumn">, where: string): RoleMap {
  let roles: Record<string, Role> = { ...start };
  const names = ds.columns.map((c) => c.meta.name);
  const idOf = (n: string) => ds.columns[columnIndex(names, n, where)]!.meta.id;
  if (mapped.roles) roles = applyRoles(ds, roles, mapped.roles, where);
  if (mapped.idColumn) roles[idOf(mapped.idColumn)] = "id";
  if (mapped.target) {
    for (const [k, r] of Object.entries(roles)) if (r === "target") roles[k] = "feature";
    roles[idOf(mapped.target)] = "target";
  }
  return roles;
}

function applyRoles(ds: CanonicalDataset, start: RoleMap, given: Record<string, unknown>, where: string): Record<string, Role> {
  const names = ds.columns.map((c) => c.meta.name);
  const roles: Record<string, Role> = { ...start };
  const holders = new Map<Role, string>();
  for (const [name, role] of Object.entries(given)) {
    const c = ds.columns[columnIndex(names, name, where)]!;
    if (!ROLES.includes(role as Role)) throw new OptionError(`${where}: "${String(role)}" is not a role (roles: ${ROLES.join(", ")}).`, { column: name, role });
    const r = role as Role;
    if (SINGLE_COLUMN_ROLES.has(r)) {
      if (holders.has(r)) throw new OptionError(`${where}: only one column can be "${r}" ("${holders.get(r)}" and "${name}").`, { role: r });
      holders.set(r, name);
      for (const [k, x] of Object.entries(roles)) if (x === r && k !== c.meta.id && !Object.keys(given).includes(ds.columns.find((q) => q.meta.id === k)!.meta.name)) roles[k] = "feature";
    }
    roles[c.meta.id] = r;
  }
  return roles;
}

/** How the steps of fixData read the cells: the words for a missing value, the marks of the numbers, the dates, the words for true and false. */
export interface Repair {
  missingTokens: string[];
  columnMissingTokens: Record<string, string[]>;
  columnDateFormats: NonNullable<DatasetLoadOptions["columnDateFormats"]>;
  columnBooleanTokens: NonNullable<DatasetLoadOptions["columnBooleanTokens"]>;
  /** Null: the usual ones, or not the same in every column. */
  numbers: { decimal: string; thousands: string | null } | null;
}

/** What a model keeps of the way its training file was read. */
export interface Reading {
  /** The options given to Dataset.load. */
  options: Record<string, unknown>;
  /** The marks of the numbers, when they are not the usual ones. */
  numbers?: { decimal: string; thousands: string | null };
  /** Lines left out at the end of the training file (a total). A new file may not have them: said, not done. */
  footer?: number;
  /** The training file was repaired (fixData): a new one can be written as it was before, or as it is after. */
  repaired?: true;
}

const NOT_KEPT = new Set(["roles", "target", "idColumn", "columns", "numericPolicy", "skipFooterRows", "name"]);

/** The options and number marks to read a new file as the one of this dataset; null when nothing is special. */
export function readingOf(state: DatasetState): Reading | null {
  let s = state;
  while (s.parent && s.ownReading !== false) s = stateOf(s.parent);
  if (s.ownReading === false && !s.repair) return null;
  const options = Object.fromEntries(Object.entries((s.options ?? {}) as Record<string, unknown>).filter(([k, v]) => v !== undefined && !NOT_KEPT.has(k)));
  // Kept for the values that could not be converted: missing in the new file too.
  const lossy = ((s.options as DatasetLoadOptions | undefined)?.columns ?? []).filter((c) => c.convertFailuresToMissing).map((c) => ({ ...c }));
  if (lossy.length) options.columns = lossy;
  const r = s.resolved;
  // A file of one row does not show that its first line is data.
  if (options.header === undefined && s.scanResult && !s.scanResult.headerPresent) options.header = false;
  const footer = Number((s.options as DatasetLoadOptions | undefined)?.skipFooterRows ?? 0);
  let marks: Reading["numbers"] | null = r && (r.decimal === "," || r.thousands !== null) ? { decimal: r.decimal, thousands: r.thousands } : null;
  if (s.repair) {
    const { missingTokens, numbers, ...perColumn } = s.repair;
    const { decimal, thousands } = options as DatasetLoadOptions;
    if (missingTokens.length) options.missingTokens = [...new Set([...((options.missingTokens as string[] | undefined) ?? FACTORY_MISSING_TOKENS), ...missingTokens])];
    for (const [k, v] of Object.entries(perColumn)) if (Object.keys(v).length) options[k] = { ...(options[k] as object | undefined), ...v };
    // The marks of the numbers are those of the file before its repair only.
    marks = numbers ?? (decimal === "," ? { decimal, thousands: thousands === "auto" || thousands === undefined ? null : thousands } : null);
    delete options.decimal;
    delete options.thousands;
  }
  if (!Object.keys(options).length && !marks && !footer) return null;
  return structuredClone({ options, ...(marks ? { numbers: marks } : {}), ...(footer ? { footer } : {}), ...(s.repair ? { repaired: true } : {}) }) as Reading;
}

/** A file (or bytes already read) read as the one a model learned from. An option about a column that the new file lacks (the target) is left out. */
export async function loadLike(file: string | ((options?: DatasetLoadOptions) => Promise<Dataset>), like: Reading | null, types: ColumnTypeOption[] = []): Promise<Dataset> {
  const load = typeof file === "string" ? (options?: DatasetLoadOptions) => Dataset.load(file, options) : file;
  if (!like) return load(types.length ? { columns: types } : undefined);
  const { columns, ...rest } = like.options as DatasetLoadOptions;
  const plain = Object.fromEntries(Object.entries(rest).filter(([k, v]) => !k.startsWith("column") && !(k === "numericAffixes" && typeof v === "object"))) as DatasetLoadOptions;
  const first = await load(plain);
  const typed = new Map(first.columns.map((c) => [c.name, c.type]));
  const options: DatasetLoadOptions = { ...plain };
  for (const [k, v] of Object.entries(rest)) {
    if (k in plain) continue;
    // A file repaired too has its dates, and its true and false, written as usual.
    const usual = (c: string) => like.repaired && ((k === "columnDateFormats" && /^Date/.test(typed.get(c)!)) || (k === "columnBooleanTokens" && typed.get(c) === "Boolean"));
    const present = Object.fromEntries(Object.entries(v as Record<string, unknown>).filter(([c]) => typed.has(c) && !usual(c)));
    if (Object.keys(present).length) (options as Record<string, unknown>)[k] = present;
  }
  const lossy = new Set((columns ?? []).map((c) => c.name));
  if (types.length) options.columns = types.map((t) => (lossy.has(t.name) ? { ...t, convertFailuresToMissing: true } : t));
  // "1,234" alone can be 1234 or 1.234: the file of the training says which.
  const found = stateOf(first).scan?.detections as { decimal?: { confidence: number } } | undefined;
  if (like.numbers && plain.decimal === undefined && plain.thousands === undefined && (found?.decimal?.confidence ?? 1) < 1) {
    // After a repair, no number has a comma: "1,234" is written as before it. "1.234" can be written as before (1234), or as after (1.234).
    if (!like.repaired || stateOf(first).resolved?.thousands === ",") Object.assign(options, like.numbers);
    else if (like.numbers.thousands === ".") {
      const row = (o: DatasetLoadOptions) => `Dataset.load(file, ${JSON.stringify(o)})`;
      throw new OptionError(`“${first.name}”: its numbers can be read in two ways. The training file was repaired (fixData), and “.” grouped the thousands before the repair: a number such as 1.234 is 1234 in a file written like it, and 1.234 in a repaired one. Give the dataset: ${row({ decimal: like.numbers.decimal as ",", thousands: "." })}, or ${row({ decimal: ".", thousands: null })}.`, { option: "data" });
    }
  }
  return Object.keys(options).length === Object.keys(plain).length ? first : load(options);
}

const cell = (c: CanonicalDataset["columns"][number], i: number): string | null => {
  if (!c.valid[i]) return null;
  const v = c.values[i]!;
  return typeof v === "object" ? String(v.epochMs) : typeof v === "string" ? `"${v}` : String(typeof v === "boolean" ? Number(v) : v);
};

/** The dataset as imported that `d` was made from. */
export function importedFrom(d: Dataset): Dataset {
  let root = d;
  for (let p = stateOf(root).parent; p; p = stateOf(p).parent) root = p;
  return root;
}

/** The rows of `d` have, in these columns, the values that were imported (whatever its script did to the others). */
export function asImported(d: Dataset, columns: ReadonlySet<string>): boolean {
  const root = stateOf(importedFrom(d));
  if (root.prep) return false;
  const ds = stateOf(d).ds;
  const at = new Map(root.ds.rowIds.map((id, i) => [id, i]));
  const rows = ds.rowIds.map((id) => at.get(id));
  return !rows.includes(undefined) && [...columns].every((n) => {
    const [a, b] = [ds.columns.find((c) => c.meta.name === n), root.ds.columns.find((c) => c.meta.name === n)];
    return !!a && !!b && a.valid.every((_, i) => cell(a, i) === cell(b, rows[i]!));
  });
}

type Trained = ReadonlyArray<{ name: string; type: StoredColumnType }>;
type Alike = (a: StoredColumnType, b: StoredColumnType) => boolean;

/** The columns whose values differ between two readings of one file (when the second one gives the type of the training), with the first value of each. */
export function otherValues(a: Dataset, b: Dataset, trained: Trained, alike: Alike): Array<{ name: string; here: string; there: string }> {
  const [x, y] = [stateOf(a), stateOf(b)];
  if (y.needsFixing || x.ds.rowIds.length !== y.ds.rowIds.length) return [];
  return trained.flatMap(({ name, type }) => {
    const [p, q] = [x.ds, y.ds].map((ds) => ds.columns.find((c) => c.meta.name === name));
    if (!p || !q || !q.valid.some(Boolean) || !alike(q.meta.storedType, type)) return [];
    const row = p.valid.findIndex((_, i) => cell(p, i) !== cell(q, i));
    const say = (c: typeof p) => cell(c, row)?.replace(/^"/, "") ?? "a missing value";
    return row < 0 ? [] : [{ name, here: say(p), there: say(q) }];
  });
}

/**
 * A new file is read by its own marks. Loaded without an option that the training file needed ("12,35" with a decimal
 * comma, "-999" for missing), it would give other numbers without an error: the columns where it does, and the
 * options to give. What the caller said when loading the file wins. Null: nothing to say.
 */
export async function readOtherwise(d: Dataset, like: Reading | null, trained: Trained, alike: Alike): Promise<{ columns: Array<{ name: string; here: string; there: string }>; options: Record<string, unknown> } | null> {
  const file = importedFrom(d);
  const st = stateOf(file);
  if (!like || st.needsFixing || st.ownReading === false || !st.source || st.source.of !== st.ds) return null;
  const { columns: types, ...given } = Object.fromEntries(Object.entries((st.options ?? {}) as DatasetLoadOptions).filter(([, v]) => v !== undefined)) as DatasetLoadOptions;
  const more = Object.fromEntries(Object.entries(like.options).filter(([k]) => !(k in given) && !(k === "columns" && types)));
  const numbers = "decimal" in given || "thousands" in given ? undefined : like.numbers;
  if (!Object.keys(more).length && !numbers) return null;
  const bytes = st.source.bytes;
  const again = (options?: DatasetLoadOptions) => datasetFromBytes(bytes, options, { name: st.name, fileName: st.fileName, path: st.path, stamp: st.stamp });
  const other = await loadLike(again, { options: { ...given, ...more }, ...(numbers ? { numbers } : {}) }, types ?? []).catch(() => null);
  const columns = other ? otherValues(file, other, trained, alike) : [];
  if (!columns.length) return null;
  return { columns, options: { ...more, ...(numbers ? { decimal: numbers.decimal, ...(numbers.thousands !== null ? { thousands: numbers.thousands } : {}) } : {}) } };
}

const LOAD_EXTRA_FROM_TEXT = ["name"] as const;

export interface RowsOptions {
  /** The dataset's name (default "dataset.csv"). */
  name?: string;
  /** Type of some columns, instead of the detected one: `{ zip_code: "Categorical" }`. */
  types?: Record<string, StoredColumnType>;
  /** Column roles by name. */
  roles?: Record<string, Role>;
  /** The target column. */
  target?: string;
  /** The identifier column. */
  idColumn?: string;
}
const ROWS_KEYS = ["name", "types", "roles", "target", "idColumn"];

/** The dataset's name, and the other options. */
function nameAnd(options: { name?: string } | undefined, where: string): { name: string; rest: Record<string, unknown> | undefined } {
  if (options !== undefined && (!options || typeof options !== "object" || Array.isArray(options))) throw new OptionError(`${where}: options must be an object.`, {});
  const { name = "dataset.csv", ...rest } = options ?? {};
  if (typeof name !== "string" || !name) throw new OptionError(`${where}: "name" must be a non-empty text.`, { option: "name" });
  return { name, rest };
}

export class Dataset {
  /** Use Dataset.load, Dataset.loadMany, Dataset.fromText or Dataset.tutorial. */
  private constructor() {}

  /** A CSV, TSV or TXT file. */
  static async load(file: string, options?: DatasetLoadOptions): Promise<Dataset> {
    if (typeof file !== "string" || !file) throw new FileError("Dataset.load: give the path of a CSV file.", { path: String(file) });
    const abs = path.resolve(file);
    await refuseTooLong(abs);
    const bytes = await readBytes(abs);
    const stamp = await fileStamp(abs, bytes);
    return datasetFromBytes(bytes, options, { name: path.basename(abs), fileName: path.basename(abs), path: abs, stamp });
  }

  /** Several files with the same options, one after the other. */
  static async loadMany(files: readonly string[], options?: DatasetLoadOptions): Promise<Dataset[]> {
    if (!Array.isArray(files)) throw new FileError("Dataset.loadMany: give a list of paths.", { path: String(files) });
    const out: Dataset[] = [];
    for (const f of files) out.push(await Dataset.load(f, options));
    return out;
  }

  /**
   * The tables of a ZIP (such as the
   * train / validation / test parts of a dataset): one Dataset per CSV, TSV or TXT file, in the ZIP's order,
   * each read as `Dataset.load` reads a file.
   */
  static async loadZip(file: string, options?: DatasetLoadOptions): Promise<Dataset[]> {
    if (typeof file !== "string" || !file) throw new FileError("Dataset.loadZip: give the path of a ZIP file.", { path: String(file) });
    const out: Dataset[] = [];
    for (const t of await readZipTables(file, "Dataset.loadZip")) out.push(await datasetFromBytes(t.bytes, options, { name: t.name, fileName: t.name, path: null, stamp: null }));
    return out;
  }

  /** CSV text (no file). `name` names the dataset (default "dataset.csv"). */
  static async fromText(csvText: string, options?: DatasetLoadOptions & { name?: string }): Promise<Dataset> {
    if (typeof csvText !== "string") throw new OptionError("Dataset.fromText: give the CSV text.", {});
    const { name, rest } = nameAnd(options, "Dataset.fromText");
    return datasetFromBytes(new TextEncoder().encode(csvText), rest, { name, fileName: null, path: null, stamp: null }, LOAD_EXTRA_FROM_TEXT);
  }

  /** A CSV file received as bytes (an upload), read exactly as `Dataset.load` reads a file. */
  static async fromBuffer(bytes: Uint8Array | ArrayBuffer, options?: DatasetLoadOptions & { name?: string }): Promise<Dataset> {
    if (!(bytes instanceof Uint8Array) && !(bytes instanceof ArrayBuffer)) throw new OptionError("Dataset.fromBuffer: give the file's bytes (a Buffer, a Uint8Array or an ArrayBuffer).", {});
    const { name, rest } = nameAnd(options, "Dataset.fromBuffer");
    // A copy: the caller may reuse its buffer.
    return datasetFromBytes(new Uint8Array(bytes instanceof ArrayBuffer ? bytes : Uint8Array.from(bytes)), rest, { name, fileName: null, path: null, stamp: null });
  }

  /**
   * Rows as plain objects, as received in JSON: `[{ age: 42, city: "Paris" }, …]`. Read as the same
   * table in a CSV file: numbers and booleans keep their type, the type of a column of texts is
   * detected (dates, categories…), or given in `types`.
   * `null`, `undefined`, `NaN`, `""` and an absent key are missing values.
   */
  static async fromRows(rows: ReadonlyArray<Row>, options: RowsOptions = {}): Promise<Dataset> {
    const where = "Dataset.fromRows";
    const { name, rest } = nameAnd(options, where);
    const { types, ...o } = rest as Omit<RowsOptions, "name">;
    const bad = Object.keys(o).filter((k) => !["roles", "target", "idColumn"].includes(k));
    if (bad.length) throw new OptionError(`${where}: unknown option${bad.length > 1 ? "s" : ""} ${unknownNames(bad, ROWS_KEYS)}. Known options: ${ROWS_KEYS.join(", ")}.`, { unknown: bad });
    if (types !== undefined && (!types || typeof types !== "object" || Array.isArray(types))) throw new OptionError(`${where}: "types" is { column: type }.`, { option: "types" });
    if (Array.isArray(rows) && rows[0]) checkRoom(name, "fromRows", rows.length * Object.keys(rows[0]).length);
    const { text, types: known } = rowsToCsv(rows, where);
    const given = { ...known, ...types };
    const load: DatasetLoadOptions = { encoding: "utf-8", separator: ",", quoteChar: '"', header: true, commentPrefix: null, decimal: ".", thousands: null, numericAffixes: "off", trim: false, missingTokens: [MISSING_TOKEN], ...(o as DatasetLoadOptions), columns: Object.entries(given).map(([n, type]) => ({ name: n, type })) };
    const d = await datasetFromBytes(new TextEncoder().encode(text), load, { name, fileName: null, path: null, stamp: null });
    Object.assign(stateOf(d), { ownReading: false, ...prepOfRows(rows) });
    return d;
  }

  /** The tutorial dataset (Breast Cancer Wisconsin, Diagnostic; UCI, CC BY 4.0). */
  static async tutorial(): Promise<Dataset> {
    const bytes = new TextEncoder().encode((await import("../embedded/tutorial")).tutorialCsv());
    return datasetFromBytes(bytes, undefined, { name: TUTORIAL_FILE_NAME, fileName: TUTORIAL_FILE_NAME, path: null, stamp: null });
  }

  get name(): string {
    return stateOf(this).name;
  }
  /** The file's name (null for text and the tutorial loaded from the package). */
  get fileName(): string | null {
    return stateOf(this).fileName;
  }
  get path(): string | null {
    return stateOf(this).path;
  }
  get version(): number {
    return stateOf(this).ds.version;
  }
  get fingerprint(): string {
    return stateOf(this).ds.fingerprint;
  }
  get nRows(): number {
    return stateOf(this).ds.rowIds.length;
  }
  get nCols(): number {
    return stateOf(this).ds.columns.length;
  }
  get columns(): DatasetColumn[] {
    const s = stateOf(this);
    return s.ds.columns.map((c) => ({ name: c.meta.name, type: c.meta.storedType, role: s.roles[c.meta.id] ?? "feature", missing: c.valid.reduce((a, ok) => a + (ok ? 0 : 1), 0) }));
  }
  /** What to check in the data as it was read: numbers or dates that read in two ways, columns renamed, rows completed… For the result of a script: what its steps said too. Empty when nothing. */
  get warnings(): string[] {
    const s = stateOf(this).scan as { warnings?: string[] } | null;
    return [...(s?.warnings ?? []), ...(stateOf(this).runWarnings ?? [])];
  }
  /** What the import detected and decided (null when the file needs fixing). */
  get scan(): Record<string, unknown> | null {
    const s = stateOf(this).scan;
    return s ? structuredClone(s) : null;
  }
  get needsFixing(): { stage: "decode" | "commit"; reasons: string[] } | null {
    const n = stateOf(this).needsFixing;
    return n ? { stage: n.stage, reasons: [...n.reasons] } : null;
  }
  /** When the data was read (the profile describes the data as loaded then). */
  get loadedAt(): string {
    return stateOf(this).loadedAt;
  }
  /** A preprocessing step learned from every row of this dataset's source (no split): fine to explore, not to evaluate a model. */
  get explorationFit(): boolean {
    return !!stateOf(this).explorationFit;
  }
  get target(): string | null {
    const s = stateOf(this);
    const c = s.ds.columns.find((x) => s.roles[x.meta.id] === "target");
    return c ? c.meta.name : null;
  }
  get roles(): Record<string, Role> {
    const s = stateOf(this);
    return Object.fromEntries(s.ds.columns.map((c) => [c.meta.name, s.roles[c.meta.id] ?? "feature"]));
  }
  get versions(): DatasetVersion[] {
    return stateOf(this).history.map((v) => ({ ...v }));
  }
  get parent(): Dataset | null {
    return stateOf(this).parent;
  }
  /** This dataset and its parents (oldest first): what made each. */
  get lineage(): Array<{ name: string; version: number; fingerprint: string; madeBy: string | null }> {
    const chain: Array<{ name: string; version: number; fingerprint: string; madeBy: string | null }> = [];
    for (let d: Dataset | null = this; d; d = stateOf(d).parent) {
      const s = stateOf(d);
      const last = s.history[s.history.length - 1]!;
      chain.unshift({ name: s.name, version: last.version, fingerprint: last.fingerprint, madeBy: last.madeBy });
    }
    return chain;
  }

  /** The figures of the profile of this version (computed once per version). */
  get profile(): DatasetProfile {
    return profileOf(this);
  }

  /** Correlations of the numeric columns ("pearson", the profile's; "spearman"; "kendall"). */
  correlations(method: "pearson" | "spearman" | "kendall" = "pearson"): CorrelationResult {
    const m = checkCorrMethod(method);
    return m === "pearson" ? profileOf(this).correlations : correlationsOf(requireImported(this, "correlations"), m);
  }

  /** The same data with `column` as the target (null: no target). A new handle. */
  setTarget(column: string | number | null): Dataset {
    const s = requireImported(this, "setTarget");
    const roles: Record<string, Role> = { ...s.roles };
    for (const [k, r] of Object.entries(roles)) if (r === "target") roles[k] = "feature";
    if (column !== null) {
      const c = s.ds.columns[columnIndex(s.ds.columns.map((x) => x.meta.name), column, "setTarget")]!;
      roles[c.meta.id] = "target";
    }
    return handleOf({ ...s, roles });
  }

  /** The same data with these column roles (others unchanged). A new handle. */
  setRoles(roles: Record<string, Role>): Dataset {
    const s = requireImported(this, "setRoles");
    if (!roles || typeof roles !== "object" || Array.isArray(roles)) throw new OptionError("setRoles: give { column: role }.", {});
    return handleOf({ ...s, roles: applyRoles(s.ds, s.roles, roles, "setRoles") });
  }

  /** The same data under another name. A new handle. */
  duplicate(name?: string): Dataset {
    const s = requireImported(this, "duplicate");
    if (name !== undefined && (typeof name !== "string" || !name)) throw new OptionError("duplicate: the name must be a non-empty text.", {});
    return handleOf({ ...s, name: name ?? `${s.name} (copy)`, history: s.history.map((v) => ({ ...v })) });
  }

  /** The rows as plain objects { column: value } (missing: null). */
  rows(selection: RowSelection = null): Array<Record<string, CellValue>> {
    const s = requireImported(this, "rows");
    const at = resolveRowSelection(selection, s.ds.rowIds.length);
    checkRoom(s.name, "rows", at.length * s.ds.columns.length);
    const rows = at.map((i) => Object.fromEntries(s.ds.columns.map((c) => [c.meta.name, cellValue(c, i)])));
    if (s.prep) rows.forEach((r, k) => PREPARED_ROWS.set(r, { from: this, row: at[k]! }));
    return rows;
  }

  /** Write the data as CSV; returns the path written. */
  async toCsv(file: string, options: CsvOptions = {}): Promise<string> {
    const text = this.toCsvText(options);
    const s = stateOf(this);
    const [target] = await outputPaths(file, null, { inputs: s.path ? [s.path] : [], ...(s.fileName ? { stem: s.fileName } : {}) });
    await writeAtomic(target!, text);
    return target!;
  }

  /** The data as a CSV text: what `toCsv` writes. */
  toCsvText(options: CsvOptions = {}): string {
    const s = requireImported(this, "toCsv");
    checkRoom(s.name, "csv", s.ds.rowIds.length * s.ds.columns.length);
    const keys = ["separator", "decimal", "naToken", "includeRowIds", "bom", "lineEnding"];
    if (!options || typeof options !== "object") throw new OptionError("toCsv: options must be an object.", {});
    const bad = Object.keys(options).filter((k) => !keys.includes(k));
    if (bad.length) throw new OptionError(`toCsv: unknown option${bad.length > 1 ? "s" : ""} ${unknownNames(bad, keys)}. Known options: ${keys.join(", ")}.`, { unknown: bad });
    const o: CsvExportOptions = {
      separator: options.separator ?? DEFAULT_CSV_EXPORT.separator,
      decimal: options.decimal ?? DEFAULT_CSV_EXPORT.decimal,
      naToken: options.naToken ?? DEFAULT_CSV_EXPORT.naToken,
      includeRowIds: options.includeRowIds ?? DEFAULT_CSV_EXPORT.includeRowIds,
      bom: options.bom ?? DEFAULT_CSV_EXPORT.bom,
      lineEnding: options.lineEnding ?? DEFAULT_CSV_EXPORT.lineEnding,
    };
    if (![",", ";", "\t", "|"].includes(o.separator)) throw new OptionError('toCsv: "separator" must be ",", ";", "\\t" or "|".', { option: "separator" });
    if (![".", ","].includes(o.decimal)) throw new OptionError('toCsv: "decimal" must be "." or ",".', { option: "decimal" });
    if (typeof o.naToken !== "string") throw new OptionError('toCsv: "naToken" must be a text.', { option: "naToken" });
    if (typeof o.includeRowIds !== "boolean" || typeof o.bom !== "boolean") throw new OptionError('toCsv: "includeRowIds" and "bom" are true or false.', {});
    if (!["\n", "\r\n"].includes(o.lineEnding)) throw new OptionError('toCsv: "lineEnding" must be "\\n" or "\\r\\n".', { option: "lineEnding" });
    const problems = csvExportProblems(o);
    if (problems.length) throw new OptionError(`toCsv: ${problems.join(" ")}`, { problems });
    return writeText(`The CSV of the dataset '${s.name}'`, s.name, "Take its rows by parts with rows({ start, stop }), or keep fewer columns.", () => datasetToCsv(s.ds, o));
  }

  /** Columns only in one dataset, columns whose type differs, and the row counts. */
  compare(other: Dataset): SchemaDiffResult {
    const a = requireImported(this, "compare");
    const b = requireImported(other, "compare");
    const d = schemaDiff(a.ds, b.ds);
    return { onlyA: d.onlyA, onlyB: d.onlyB, typeChanged: d.typeChanged, same: d.same, rowsA: d.rowsA, rowsB: d.rowsB };
  }

  /** The source file changed (or disappeared) since it was read. Text and the tutorial: false. */
  async isStale(): Promise<boolean> {
    const s = stateOf(this);
    return s.stamp ? isStale(s.stamp) : false;
  }

  /** The source file read again, with the same options and the same roles (a new handle). */
  async reload(): Promise<Dataset> {
    const s = stateOf(this);
    if (!s.path) throw new FileError(`“${s.name}” was not loaded from a file.`, { path: s.name });
    const d = await Dataset.load(s.path, s.options as DatasetLoadOptions);
    // The roles given since (setRoles, setTarget) stay.
    const [a, b] = [this.columns, d.columns];
    const changed = b.filter((c) => a.some((x) => x.name === c.name && x.role !== c.role)).map((c) => [c.name, a.find((x) => x.name === c.name)!.role]);
    return changed.length && !d.needsFixing ? d.setRoles(Object.fromEntries(changed) as Record<string, Role>) : d;
  }

  toJSON(): Record<string, unknown> {
    const s = stateOf(this);
    return { name: s.name, fileName: s.fileName, version: s.ds.version, fingerprint: s.ds.fingerprint, nRows: this.nRows, nCols: this.nCols, columns: this.columns, needsFixing: this.needsFixing };
  }
}

shownAs(Dataset, (d) => {
  if (d.needsFixing) return `Dataset “${d.name}”: to repair first, with fixData`;
  const names = d.columns.map((c) => c.name);
  return `Dataset “${d.name}”: ${d.nRows} rows × ${names.length} columns (${names.slice(0, 20).join(", ")}${names.length > 20 ? ", …" : ""})`;
});
