/**
 * `Dataset` (SDK Implementation §7, §18.4): a dataset loaded exactly as the No-Code Import page
 * loads it (`runImport`: the same detections, type inference, overrides and policies), with its
 * column roles and its versions. A file whose fields can be read but not typed is "Needs fixing",
 * as in No-Code: only fixData, checkCell, setCell, describeDataset and printDataset (raw text)
 * accept it.
 */
import { readZipTables } from "../internal/files";
import path from "node:path";
import { isBreaking, rawTableOfScan, runImport, TUTORIAL_FILE_NAME, uniqueDatasetId } from "../../../../src/app-core/import";
import { textDataset } from "../../../../src/preprocessing/fix/raw-dataset";
import type { RawTable } from "../../../../src/preprocessing/fix/steps";
import type { ScanResult } from "../../../../src/preprocessing/import/scan";
import type { ResolvedImportSettings } from "../../../../src/preprocessing/import/settings";
import { csvExportProblems, datasetToCsv, DEFAULT_CSV_EXPORT, schemaDiff, type CsvExportOptions } from "../../../../src/dataset/csv-export";
import type { CanonicalDataset, StoredColumnType } from "../../../../src/dataset/types";
import { defaultRoles, ROLES, SINGLE_COLUMN_ROLES, type Role, type RoleMap } from "../../../../src/workspace/roles";
import type { Workspace } from "../../../../src/workspace/workspace";
import type { VersionPrep } from "../../../../src/pipeline/lineage";
import { ColumnNotFoundError, ColumnTypeError, CsvError, DatasetNeedsFixingError, EncodingError, FileError, OptionError } from "../internal/errors";
import { snakeOf } from "../internal/names";
import { closest } from "../internal/options";
import { resolveRowSelection, type RowSelection } from "../models/row-selection";
import { loadEngine } from "../runtime/engine";
import { fileStamp, isStale, outputPaths, readBytes, writeAtomic, type FileStamp } from "../runtime/fs";
import { tutorialPath } from "../runtime/paths";
import { mapLoadOptions, type DatasetLoadOptions, type MappedLoadOptions } from "./load-options";
import { cellValue, type CellValue } from "./values";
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
  /** What made this version: null for the import, otherwise the operation (for example "setCell"). */
  made_by: string | null;
}

export interface SchemaDiffResult {
  only_a: string[];
  only_b: string[];
  type_changed: Array<{ name: string; a: string; b: string }>;
  same: string[];
  rows_a: number;
  rows_b: number;
}

export interface CsvOptions {
  separator?: "," | ";" | "\t" | "|";
  decimal?: "." | ",";
  na_token?: string;
  include_row_ids?: boolean;
  bom?: boolean;
  line_ending?: "\n" | "\r\n";
}

/** Everything a handle holds (shared with the other data modules, not public). */
export interface DatasetState {
  ds: CanonicalDataset;
  roles: RoleMap;
  name: string;
  fileName: string | null;
  path: string | null;
  stamp: FileStamp | null;
  bytes: Uint8Array | null;
  options: unknown;
  mapped: MappedLoadOptions;
  scanResult: ScanResult | null;
  resolved: ResolvedImportSettings | null;
  scan: Record<string, unknown> | null;
  needsFixing: { stage: "decode" | "commit"; reasons: string[]; raw: RawTable } | null;
  history: DatasetVersion[];
  parent: Dataset | null;
  loadedAt: string;
  /** How this version was made from the data as imported (Preprocessing runs), as No-Code keeps it. */
  prep?: VersionPrep | undefined;
  /** A step learned from every row (no split): not for evaluation. */
  explorationFit?: boolean;
}

const STATE = new WeakMap<Dataset, DatasetState>();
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
  return d;
}

/** Throws DatasetNeedsFixingError when the dataset could not be imported. */
export function requireImported(d: Dataset, action: string): DatasetState {
  const s = stateOf(d);
  if (s.needsFixing) {
    throw new DatasetNeedsFixingError(`“${s.name}” needs fixing first (fixData): ${action} needs an imported dataset. Reasons: ${s.needsFixing.reasons.join(" ")}`, { dataset: s.name, stage: s.needsFixing.stage, reasons: s.needsFixing.reasons });
  }
  return s;
}

/** camelCase keys → snake_case, recursively; per-column maps keep their column names. */
const COLUMN_MAPS = new Set(["columnMissingTokens", "booleanTokens", "columnBooleanTokens", "numericAffixes", "columnDateFormats"]);
export function snakeDeep(v: unknown, keepKeys = false): unknown {
  if (Array.isArray(v)) return v.map((x) => snakeDeep(x));
  if (v && typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype) {
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [keepKeys ? k : snakeOf(k), snakeDeep(x, !keepKeys && COLUMN_MAPS.has(k))]));
  }
  return v;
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

const emptyWorkspace = { datasets: new Map() } as unknown as Workspace;

/** Bytes → a handle, exactly as the No-Code Import page imports a file. */
export async function datasetFromBytes(bytes: Uint8Array, options: unknown, src: { name: string; fileName: string | null; path: string | null; stamp: FileStamp | null }, extraKeys: readonly string[] = []): Promise<Dataset> {
  const mapped = mapLoadOptions(options, extraKeys);
  await loadEngine();
  const id = uniqueDatasetId(emptyWorkspace, src.fileName ?? src.name);
  const out = await runImport(bytes, mapped.draft, mapped.overrides, id, mapped.numeric, undefined, mapped.extras);
  const missing = out.dropped.filter((d) => d.reason === "missing").map((d) => d.name);
  if (missing.length && out.base.ok) {
    const names = out.base.scan.columnNames;
    throw new ColumnNotFoundError(`Dataset.load: "columns" names ${missing.map((m) => `"${m}"`).join(", ")}, not in the file (columns: ${names.join(", ")}).`, { column: missing[0]!, suggestions: closest(missing[0]!, names) });
  }
  const base: Omit<DatasetState, "ds" | "roles" | "scanResult" | "resolved" | "scan" | "needsFixing" | "history"> = {
    name: src.name,
    fileName: src.fileName,
    path: src.path,
    stamp: src.stamp,
    bytes,
    options,
    mapped,
    parent: null,
    loadedAt: new Date().toISOString(),
  };
  if (!out.base.ok) {
    if (out.base.stage === "decode") throw new EncodingError(`${src.name}: ${out.base.errors.join(" ")}`, { reasons: out.base.errors, file: src.path });
    if (!isBreaking(out) || !out.base.scan) throw new CsvError(`${src.name}: ${out.base.errors.join(" ")}`, { reasons: out.base.errors, file: src.path });
    // Read but not typed: "Needs fixing", with the fields as written (No-Code's commitNeedsFixing).
    const raw = rawTableOfScan(bytes, mapped.draft, out.base.scan);
    const ds = await textDataset(raw, id);
    return handleOf({ ...base, ds, roles: defaultRoles(ds), scanResult: out.base.scan, resolved: null, scan: null, needsFixing: { stage: "commit", reasons: out.base.errors, raw }, history: [{ version: ds.version, fingerprint: ds.fingerprint, made_by: null }] });
  }
  const final = out.final;
  if (!final || !final.ok) {
    const failing = final && !final.ok ? final.failingRows ?? {} : {};
    const errors = final && !final.ok ? final.errors : ["The import did not complete."];
    throw new ColumnTypeError(`${src.name}: ${errors.join(" ")}${Object.keys(failing).length ? " Give convert_failures_to_missing: true to make those values missing." : ""}`, { reasons: errors, failing_rows: failing });
  }
  const ds = final.dataset;
  const roles = rolesFromOptions(ds, defaultRoles(ds), mapped, "Dataset.load");
  const scan = snakeDeep({ detections: out.base.detections, inferences: final.inferences, warnings: final.warnings, resolvedSettings: out.base.resolved }) as Record<string, unknown>;
  return handleOf({ ...base, ds, roles, scanResult: out.base.scan, resolved: out.base.resolved, scan, needsFixing: null, history: [{ version: ds.version, fingerprint: ds.fingerprint, made_by: null }] });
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

const LOAD_EXTRA_FROM_TEXT = ["name"] as const;

export class Dataset {
  /** Use Dataset.load, Dataset.loadMany, Dataset.fromText or Dataset.tutorial. */
  private constructor() {}

  /** A CSV file, read exactly as the No-Code Import page reads it. */
  static async load(file: string, options?: DatasetLoadOptions): Promise<Dataset> {
    if (typeof file !== "string" || !file) throw new FileError("Dataset.load: give the path of a CSV file.", { path: String(file) });
    const abs = path.resolve(file);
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
   * The tables of a ZIP that No-Code downloaded (several datasets "as one ZIP", such as a script's
   * train / validation / test parts): one Dataset per CSV, TSV or TXT file, in the ZIP's order,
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
    const name = options?.name ?? "dataset.csv";
    if (typeof name !== "string" || !name) throw new OptionError('Dataset.fromText: "name" must be a non-empty text.', { option: "name" });
    const rest = options ? Object.fromEntries(Object.entries(options).filter(([k]) => k !== "name")) : undefined;
    return datasetFromBytes(new TextEncoder().encode(csvText), rest, { name, fileName: null, path: null, stamp: null }, LOAD_EXTRA_FROM_TEXT);
  }

  /** The tutorial dataset (Breast Cancer Wisconsin, Diagnostic; UCI, CC BY 4.0), as No-Code imports it. */
  static async tutorial(): Promise<Dataset> {
    const p = tutorialPath();
    if (!p) throw new FileError("The tutorial dataset is missing from the package.", { path: "assets/breast-cancer-dataset.csv" });
    const bytes = await readBytes(p);
    return datasetFromBytes(bytes, undefined, { name: TUTORIAL_FILE_NAME, fileName: TUTORIAL_FILE_NAME, path: null, stamp: null });
  }

  get name(): string {
    return stateOf(this).name;
  }
  /** The file's name (null for text and the tutorial loaded from the package). */
  get file_name(): string | null {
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
  get n_rows(): number {
    return stateOf(this).ds.rowIds.length;
  }
  get n_cols(): number {
    return stateOf(this).ds.columns.length;
  }
  get columns(): DatasetColumn[] {
    const s = stateOf(this);
    return s.ds.columns.map((c) => ({ name: c.meta.name, type: c.meta.storedType, role: s.roles[c.meta.id] ?? "feature", missing: c.valid.reduce((a, ok) => a + (ok ? 0 : 1), 0) }));
  }
  /** What the import detected and decided (null when the file needs fixing). */
  get scan(): Record<string, unknown> | null {
    const s = stateOf(this).scan;
    return s ? structuredClone(s) : null;
  }
  get needs_fixing(): { stage: "decode" | "commit"; reasons: string[] } | null {
    const n = stateOf(this).needsFixing;
    return n ? { stage: n.stage, reasons: [...n.reasons] } : null;
  }
  /** When the data was read (the profile describes the data as loaded then). */
  get loaded_at(): string {
    return stateOf(this).loadedAt;
  }
  /** A preprocessing step learned from every row of this dataset's source (no split): fine to explore, not to evaluate a model. */
  get exploration_fit(): boolean {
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
  get lineage(): Array<{ name: string; version: number; fingerprint: string; made_by: string | null }> {
    const chain: Array<{ name: string; version: number; fingerprint: string; made_by: string | null }> = [];
    for (let d: Dataset | null = this; d; d = stateOf(d).parent) {
      const s = stateOf(d);
      const last = s.history[s.history.length - 1]!;
      chain.unshift({ name: s.name, version: last.version, fingerprint: last.fingerprint, made_by: last.made_by });
    }
    return chain;
  }

  /** The No-Code Profile view's figures for this version (computed once per version). */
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
    return resolveRowSelection(selection, s.ds.rowIds.length).map((i) => Object.fromEntries(s.ds.columns.map((c) => [c.meta.name, cellValue(c, i)])));
  }

  /** Write the data as CSV (No-Code's export); returns the path written. */
  async toCsv(file: string, options: CsvOptions = {}): Promise<string> {
    const s = requireImported(this, "toCsv");
    const keys = ["separator", "decimal", "na_token", "include_row_ids", "bom", "line_ending"];
    if (!options || typeof options !== "object") throw new OptionError("toCsv: options must be an object.", {});
    const bad = Object.keys(options).filter((k) => !keys.includes(k));
    if (bad.length) throw new OptionError(`toCsv: unknown option${bad.length > 1 ? "s" : ""} ${bad.map((k) => { const c = closest(k, keys); return `"${k}"${c.length ? ` (did you mean "${c[0]}"?)` : ""}`; }).join(", ")}. Known options: ${keys.join(", ")}.`, { unknown: bad });
    const o: CsvExportOptions = {
      separator: options.separator ?? DEFAULT_CSV_EXPORT.separator,
      decimal: options.decimal ?? DEFAULT_CSV_EXPORT.decimal,
      naToken: options.na_token ?? DEFAULT_CSV_EXPORT.naToken,
      includeRowIds: options.include_row_ids ?? DEFAULT_CSV_EXPORT.includeRowIds,
      bom: options.bom ?? DEFAULT_CSV_EXPORT.bom,
      lineEnding: options.line_ending ?? DEFAULT_CSV_EXPORT.lineEnding,
    };
    if (![",", ";", "\t", "|"].includes(o.separator)) throw new OptionError('toCsv: "separator" must be ",", ";", "\\t" or "|".', { option: "separator" });
    if (![".", ","].includes(o.decimal)) throw new OptionError('toCsv: "decimal" must be "." or ",".', { option: "decimal" });
    if (typeof o.naToken !== "string") throw new OptionError('toCsv: "na_token" must be a text.', { option: "na_token" });
    if (typeof o.includeRowIds !== "boolean" || typeof o.bom !== "boolean") throw new OptionError('toCsv: "include_row_ids" and "bom" are true or false.', {});
    if (!["\n", "\r\n"].includes(o.lineEnding)) throw new OptionError('toCsv: "line_ending" must be "\\n" or "\\r\\n".', { option: "line_ending" });
    const problems = csvExportProblems(o);
    if (problems.length) throw new OptionError(`toCsv: ${problems.join(" ")}`, { problems });
    const [target] = await outputPaths(file, null, { inputs: s.path ? [s.path] : [], ...(s.fileName ? { stem: s.fileName } : {}) });
    await writeAtomic(target!, datasetToCsv(s.ds, o));
    return target!;
  }

  /** Columns only in one dataset, columns whose type differs, and the row counts. */
  compare(other: Dataset): SchemaDiffResult {
    const a = requireImported(this, "compare");
    const b = requireImported(other, "compare");
    const d = schemaDiff(a.ds, b.ds);
    return { only_a: d.onlyA, only_b: d.onlyB, type_changed: d.typeChanged, same: d.same, rows_a: d.rowsA, rows_b: d.rowsB };
  }

  /** The source file changed (or disappeared) since it was read. Text and the tutorial: false. */
  async isStale(): Promise<boolean> {
    const s = stateOf(this);
    return s.stamp ? isStale(s.stamp) : false;
  }

  /** The source file read again, with the same options (a new handle). */
  async reload(): Promise<Dataset> {
    const s = stateOf(this);
    if (!s.path) throw new FileError(`“${s.name}” was not loaded from a file.`, { path: s.name });
    return Dataset.load(s.path, s.options as DatasetLoadOptions);
  }

  toJSON(): Record<string, unknown> {
    const s = stateOf(this);
    return { name: s.name, file_name: s.fileName, version: s.ds.version, fingerprint: s.ds.fingerprint, n_rows: this.n_rows, n_cols: this.n_cols, columns: this.columns, needs_fixing: this.needs_fixing };
  }
}
