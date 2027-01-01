/**
 * Reading and typing a file: the engine's import (`importCsvBytes`), then `commitScan` again with the types and
 * the numeric policies that were given.
 */
import { importCsvBytes, type ImportFileResult } from "../preprocessing/import/import-file";
import { commitScan, prepareColumn, resolveFormatContext, type ColumnTypeOverride, type CommitFailure, type CommitSuccess, type RaggedPolicy } from "../preprocessing/import/commit";
import { FACTORY_IMPORT_SETTINGS, own, type ImportSettings } from "../preprocessing/import/settings";
import type { ScanResult } from "../preprocessing/import/scan";
import { decodeCsvBytes, detectEncoding } from "../preprocessing/import/encoding";
import { parseRawText } from "../preprocessing/fix/raw-dataset";
import type { RawTable } from "../preprocessing/fix/steps";
import { collectFloatIssues, DEFAULT_NUMERIC_COMMIT_POLICY, type NumericCommitPolicy } from "../preprocessing/import/numeric-tokens";
import type { StoredColumnType } from "../dataset/types";

/** The type given to a column. */
export interface TypeOverride {
  type: StoredColumnType;
  convertFailuresToMissing: boolean;
}

/** Per-column numeric policies with a global default. What loses information must be asked for. */
export interface NumericRule {
  /** Tokens below the smallest double: store as 0. */
  underflow: boolean;
  /** More digits than a double holds: round to the nearest double. */
  excess: boolean;
}

export interface NumericChoices {
  global: NumericRule;
  columns: Record<string, Partial<NumericRule>>;
}

export const DEFAULT_NUMERIC_CHOICES: NumericChoices = { global: { underflow: false, excess: true }, columns: {} };

/** `lossy`: the columns whose values that are not of the type that was asked for become missing. */
function numericPolicyOf(n: NumericChoices, columns: readonly string[], lossy: string[]): NumericCommitPolicy {
  const pick = (k: keyof NumericRule) => columns.filter((c) => own(n.columns, c)?.[k] ?? n.global[k]);
  return {
    ...DEFAULT_NUMERIC_COMMIT_POLICY,
    acceptUnderflowColumns: pick("underflow"),
    acceptExcessPrecisionColumns: pick("excess"),
    invalidToMissingColumns: lossy,
  };
}

/** The first import: never blocked by numeric policies, so that the columns are always known. */
const FIRST_READING: NumericCommitPolicy = { ...DEFAULT_NUMERIC_COMMIT_POLICY, acceptUnderflowColumns: "*", acceptExcessPrecisionColumns: "*" };

/** How a file is read: the settings of the import, the types that were given, the numbers that a double does not hold. */
export interface ReadingOptions {
  settings: ImportSettings;
  raggedPolicy: RaggedPolicy;
  overrides: Record<string, TypeOverride>;
  numeric: NumericChoices;
}

/** Without any option: everything that can be detected is, and rows of unequal length are padded with missing values. */
export function defaultReadingOptions(): ReadingOptions {
  return { settings: { ...structuredClone(FACTORY_IMPORT_SETTINGS), encoding: "auto" }, raggedPolicy: "pad_missing", overrides: {}, numeric: structuredClone(DEFAULT_NUMERIC_CHOICES) };
}

export interface ImportOutcome {
  base: ImportFileResult;
  /** The commit with the given types and numeric policies (= base.commit when nothing applies); null: the file could not be read. */
  final: CommitSuccess | CommitFailure | null;
  /** Columns that were given a type, and that the file does not have. */
  missing: string[];
}

export async function runImport(bytes: Uint8Array, o: ReadingOptions, datasetId: string): Promise<ImportOutcome> {
  const { settings, overrides } = o;
  const commitOpts = { datasetId, raggedPolicy: o.raggedPolicy, idColumnPolicy: "do_not_delete" as const };
  const base = await importCsvBytes(bytes, settings, { ...commitOpts, numericPolicy: FIRST_READING });
  if (!base.ok) return { base, final: null, missing: [] };
  const inferred = new Map(base.commit.inferences.map((i) => [i.columnName, i.storedType]));
  const missing = Object.keys(overrides).filter((name) => !inferred.has(name));
  const list: ColumnTypeOverride[] = Object.entries(overrides)
    .filter(([name, t]) => inferred.has(name) && t.type !== inferred.get(name))
    .map(([columnName, t]) => ({ columnName, storedType: t.type, convertFailuresToMissing: t.convertFailuresToMissing }));
  const format = {
    decimal: base.resolved.decimal,
    thousands: base.resolved.thousands,
    columnMissingTokens: settings.columnMissingTokens,
    booleanTokens: settings.booleanTokens,
    columnBooleanTokens: settings.columnBooleanTokens,
    numericAffixes: base.resolved.numericAffixes,
    columnDateFormats: settings.columnDateFormats,
  };
  // Does a column stored as Float hold a number that a policy decides about?
  const scan = base.scan;
  const ctx = resolveFormatContext(scan, { format });
  const decides = scan.columnNames.some((name, c) => {
    if (!inferred.has(name) || (own(overrides, name)?.type ?? inferred.get(name)) !== "Float") return false;
    const p = prepareColumn(scan, scan.rows, c, name, ctx, settings.dateFormat, []);
    const found = collectFloatIssues(name, p.tokens.filter((_t, i) => !p.isMiss(p.rawTokens[i] ?? "")), [], ".");
    return found.underflow.length > 0 || found.excessPrecision.length > 0 || found.invalid.length > 0 || found.overflow.length > 0;
  });
  if (!list.length && !decides) return { base, final: base.commit, missing };
  const final = await commitScan(scan, {
    ...commitOpts,
    overrides: list,
    // The numeric policies that were given; a type that was asked for in spite of its failures makes them missing.
    numericPolicy: numericPolicyOf(o.numeric, scan.columnNames, list.filter((t) => t.convertFailuresToMissing).map((t) => t.columnName)),
    dateFormat: settings.dateFormat,
    format,
  });
  return { base, final, missing };
}

/** The id of a dataset, from the name of its file ("Sales 2026.csv": "sales-2026"). */
export function datasetIdOf(fileName: string): string {
  return fileName.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 32) || "dataset";
}

/** What a dataset needs from a reading, without the cells. */
export type TableRead = Pick<ImportOutcome, "final" | "missing"> & { layout: ScanLayout | null } & (
  | ({ ok: true } & Pick<Extract<ImportFileResult, { ok: true }>, "detections" | "resolved">)
  | ({ ok: false } & Pick<Extract<ImportFileResult, { ok: false }>, "stage" | "errors">)
);

export async function readTable(bytes: Uint8Array, o: ReadingOptions, datasetId: string): Promise<TableRead> {
  const { base, final, missing } = await runImport(bytes, o, datasetId);
  const common = { final, missing, layout: base.scan ? layoutOf(base.scan) : null };
  return base.ok ? { ...common, ok: true, detections: base.detections, resolved: base.resolved } : { ...common, ok: false, stage: base.stage, errors: base.errors };
}

/** The file's fields as read, when the scan read them but could not type them (a "breaking" problem: "Needs fixing"). */
export function isBreaking(out: ImportOutcome): boolean {
  return !out.base.ok && out.base.stage === "commit" && !!out.base.scan;
}

/** How a file was read: its separator, its header… without its cells. */
export type ScanLayout = Omit<ScanResult, "rows">;

/** The cells are several times larger than the typed columns: a dataset must not keep them. */
function layoutOf({ rows: _cells, ...layout }: ScanResult): ScanLayout {
  return layout;
}

/** The fields as written (ragged rows whole), read with the layout the scan resolved: the table that `fixData` repairs. */
export function rawTableOfScan(bytes: Uint8Array, settings: ImportSettings, scan: ScanLayout): RawTable {
  const decoded = decodeCsvBytes(bytes, settings.encoding === "auto" ? detectEncoding(bytes).value : settings.encoding);
  if (!decoded.ok) throw new Error(decoded.reason); // These bytes were decoded to give `scan`.
  return parseRawText(decoded.text, { separator: scan.separator, quoteChar: scan.quoteChar, headerPresent: scan.headerPresent, skipRows: scan.skipRows, skipFooterRows: scan.skipFooterRows, commentPrefix: scan.commentPrefix, trim: scan.trim });
}

/** The file name of the tutorial dataset (its text is embedded by the build). */
export const TUTORIAL_FILE_NAME = "breast-cancer-dataset.csv";
