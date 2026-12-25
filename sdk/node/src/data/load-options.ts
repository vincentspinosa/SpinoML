/**
 * `Dataset.load` options (SDK Implementation §7): each maps one to one onto the Import page's
 * settings. Omitted (or `undefined`) means the No-Code default: the Import page's draft defaults
 * (`defaultDraftSettings`: encoding, separator, header, decimal and thousands detected; rows of
 * unequal length padded with missing values). An explicit value is authoritative; `false`, `0`
 * and `""` are values.
 */
import { DEFAULT_NUMERIC_CHOICES, defaultDraftSettings, type ImportDraftSettings, type ImportExtras, type NumericChoices, type TypeOverride } from "../../../../src/app-core/import";
import { IMPORT_ENCODINGS, type ImportEncoding } from "../../../../src/preprocessing/import/encoding";
import { DATE_FORMATS, type DateFormatId } from "../../../../src/preprocessing/import/dates";
import type { BooleanTokens, ImportSettings } from "../../../../src/preprocessing/import/settings";
import type { NumericAffix, ThousandsSeparator } from "../../../../src/preprocessing/import/number-format";
import type { StoredColumnType } from "../../../../src/dataset/types";
import { ROLES, type Role } from "../../../../src/workspace/roles";
import { OptionError } from "../internal/errors";
import { closest } from "../internal/options";

export const STORED_COLUMN_TYPES: readonly StoredColumnType[] = ["Integer", "Float", "Boolean", "Categorical", "Text", "Date", "Datetime"];
const THOUSANDS: readonly ThousandsSeparator[] = [null, ",", ".", " ", "'"];

export interface ColumnTypeOption {
  name: string;
  type: StoredColumnType;
  /** Values that cannot be converted become missing (otherwise the load fails, listing the rows). */
  convert_failures_to_missing?: boolean;
}

export interface DatasetLoadOptions {
  encoding?: "auto" | ImportEncoding;
  separator?: "auto" | string;
  quote_char?: string;
  escape_char?: string;
  header?: "auto" | "present" | "absent" | boolean;
  skip_rows?: number;
  skip_footer_rows?: number;
  comment_prefix?: string | null;
  trim?: boolean;
  decimal?: "auto" | "." | ",";
  thousands?: "auto" | ThousandsSeparator;
  missing_tokens?: string[];
  column_missing_tokens?: Record<string, string[]>;
  boolean_tokens?: "auto" | BooleanTokens;
  column_boolean_tokens?: Record<string, BooleanTokens>;
  numeric_affixes?: "auto" | "off" | Record<string, NumericAffix>;
  date_format?: DateFormatId;
  column_date_formats?: Record<string, DateFormatId>;
  /** Type of some columns, instead of the inferred one. */
  columns?: ColumnTypeOption[];
  /** Rows with more or fewer fields than the header: padded with missing values (default) or refused. */
  ragged_policy?: "pad_missing" | "reject";
  /** The identifier column: its role becomes "id" (it is never deleted). */
  id_column?: string;
  /** Numbers a double cannot hold exactly: accept them (all columns, or per column). */
  numeric_policy?: { underflow?: boolean; excess?: boolean; invalid?: boolean; columns?: Record<string, { underflow?: boolean; excess?: boolean; invalid?: boolean }> };
  /** Column roles by name (default: identifier-like columns "id", the others "feature"). */
  roles?: Record<string, Role>;
  /** The target column (its role becomes "target"). */
  target?: string;
}

/** What the importer is given. */
export interface MappedLoadOptions {
  draft: ImportDraftSettings;
  extras: ImportExtras;
  overrides: Record<string, TypeOverride>;
  numeric: NumericChoices;
  roles: Record<string, Role> | null;
  target: string | null;
  idColumn: string | null;
}

const KEYS: readonly string[] = [
  "encoding", "separator", "quote_char", "escape_char", "header", "skip_rows", "skip_footer_rows", "comment_prefix", "trim", "decimal", "thousands",
  "missing_tokens", "column_missing_tokens", "boolean_tokens", "column_boolean_tokens", "numeric_affixes", "date_format", "column_date_formats",
  "columns", "ragged_policy", "id_column", "numeric_policy", "roles", "target",
];

const W = "Dataset.load";
const fail = (msg: string, option: string) => new OptionError(`${W}: ${msg}`, { option });
const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const strList = (v: unknown, k: string): string[] => {
  if (!Array.isArray(v) || v.some((x) => typeof x !== "string")) throw fail(`"${k}" must be a list of text values.`, k);
  return [...(v as string[])];
};
const oneOf = <T>(v: unknown, k: string, allowed: readonly T[]): T => {
  if (!allowed.includes(v as T)) throw fail(`"${k}" must be one of ${allowed.map((x) => JSON.stringify(x)).join(", ")} (got ${JSON.stringify(v)}).`, k);
  return v as T;
};
const nonNegInt = (v: unknown, k: string): number => {
  if (typeof v !== "number" || !Number.isInteger(v) || v < 0) throw fail(`"${k}" must be an integer ≥ 0.`, k);
  return v;
};
const bool = (v: unknown, k: string): boolean => {
  if (typeof v !== "boolean") throw fail(`"${k}" must be true or false.`, k);
  return v;
};
const tokens = (v: unknown, k: string): BooleanTokens => {
  if (!isObj(v) || Object.keys(v).some((x) => x !== "true" && x !== "false")) throw fail(`"${k}" must be { true: [...], false: [...] }.`, k);
  return { true: strList(v.true ?? [], `${k}.true`), false: strList(v.false ?? [], `${k}.false`) };
};
const perColumn = <T>(v: unknown, k: string, each: (x: unknown, key: string) => T): Record<string, T> => {
  if (!isObj(v)) throw fail(`"${k}" must be an object { column: … }.`, k);
  return Object.fromEntries(Object.entries(v).map(([c, x]) => [c, each(x, `${k}.${c}`)]));
};

/** Check and map the options (unknown keys and invalid values throw OptionError). */
export function mapLoadOptions(input: unknown, extraKeys: readonly string[] = []): MappedLoadOptions {
  const draft = defaultDraftSettings();
  const settings: Partial<ImportSettings> = {};
  const out: MappedLoadOptions = { draft, extras: { settings, explicitOverrides: true }, overrides: {}, numeric: structuredClone(DEFAULT_NUMERIC_CHOICES), roles: null, target: null, idColumn: null };
  if (input === undefined || input === null) return out;
  if (!isObj(input)) throw new OptionError(`${W}: options must be an object.`, {});
  const unknown = Object.keys(input).filter((k) => !KEYS.includes(k) && !extraKeys.includes(k));
  if (unknown.length) {
    const all = [...KEYS, ...extraKeys];
    throw new OptionError(
      `${W}: unknown option${unknown.length > 1 ? "s" : ""} ${unknown.map((k) => { const c = closest(k, all); return `"${k}"${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}`; }).join(", ")}. Known options: ${all.join(", ")}.`,
      { unknown, known: all },
    );
  }
  const o = input as Record<string, unknown>;
  const has = (k: string) => o[k] !== undefined;
  const manual = <T>(v: T) => ({ mode: "manual" as const, value: v });

  if (has("encoding")) {
    const v = oneOf(o.encoding, "encoding", ["auto", ...IMPORT_ENCODINGS] as const);
    draft.encoding = v === "auto" ? { mode: "auto", value: null } : manual(v);
  }
  if (has("separator")) {
    if (typeof o.separator !== "string" || o.separator === "") throw fail(`"separator" must be "auto" or a non-empty text (such as ",", ";", "\\t" or "|").`, "separator");
    draft.separator = o.separator === "auto" ? { mode: "auto", value: null } : manual(o.separator);
  }
  if (has("quote_char")) {
    if (typeof o.quote_char !== "string" || [...o.quote_char].length !== 1) throw fail(`"quote_char" must be one character.`, "quote_char");
    draft.quoteChar = o.quote_char;
  }
  if (has("escape_char")) {
    if (typeof o.escape_char !== "string" || [...o.escape_char].length !== 1) throw fail(`"escape_char" must be one character.`, "escape_char");
    draft.escapeChar = o.escape_char;
  }
  if (has("header")) {
    const v = oneOf(o.header, "header", ["auto", "present", "absent", true, false] as const);
    draft.header = v === "auto" ? { mode: "auto", value: null } : manual(v === true || v === "present");
  }
  if (has("skip_rows")) draft.skipRows = nonNegInt(o.skip_rows, "skip_rows");
  if (has("skip_footer_rows")) draft.skipFooterRows = nonNegInt(o.skip_footer_rows, "skip_footer_rows");
  if (has("comment_prefix")) {
    if (o.comment_prefix !== null && typeof o.comment_prefix !== "string") throw fail(`"comment_prefix" must be a text or null.`, "comment_prefix");
    draft.commentPrefix = (o.comment_prefix as string | null) ?? "";
  }
  if (has("trim")) draft.trim = bool(o.trim, "trim");
  if (has("decimal")) {
    const v = oneOf(o.decimal, "decimal", ["auto", ".", ","] as const);
    draft.decimal = v === "auto" ? { mode: "auto", value: null } : manual(v);
  }
  if (has("thousands")) {
    const v = oneOf(o.thousands, "thousands", ["auto", ...THOUSANDS] as const);
    // `null` (no thousands separator) is a value the page's draft cannot hold: set on the engine settings.
    if (v === "auto") draft.thousands = { mode: "auto", value: null };
    else settings.thousands = v;
  }
  if (has("missing_tokens")) draft.missingTokens = strList(o.missing_tokens, "missing_tokens");
  if (has("column_missing_tokens")) settings.columnMissingTokens = perColumn(o.column_missing_tokens, "column_missing_tokens", strList);
  if (has("boolean_tokens")) settings.booleanTokens = o.boolean_tokens === "auto" ? "auto" : tokens(o.boolean_tokens, "boolean_tokens");
  if (has("column_boolean_tokens")) settings.columnBooleanTokens = perColumn(o.column_boolean_tokens, "column_boolean_tokens", tokens);
  if (has("numeric_affixes")) {
    const v = o.numeric_affixes;
    if (v === "auto" || v === "off") settings.numericAffixes = v;
    else
      settings.numericAffixes = perColumn(v, "numeric_affixes", (x, k) => {
        if (!isObj(x) || typeof x.prefix !== "string" || typeof x.suffix !== "string" || Object.keys(x).some((y) => y !== "prefix" && y !== "suffix")) throw fail(`"${k}" must be { prefix, suffix }.`, k);
        return { prefix: x.prefix, suffix: x.suffix };
      });
  }
  if (has("date_format")) draft.dateFormat = oneOf(o.date_format, "date_format", DATE_FORMATS);
  if (has("column_date_formats")) draft.columnDateFormats = perColumn(o.column_date_formats, "column_date_formats", (x, k) => oneOf(x, k, DATE_FORMATS));
  if (has("ragged_policy")) draft.raggedPolicy = oneOf(o.ragged_policy, "ragged_policy", ["pad_missing", "reject"] as const);
  if (has("columns")) {
    if (!Array.isArray(o.columns)) throw fail(`"columns" must be a list of { name, type, convert_failures_to_missing? }.`, "columns");
    for (const [i, c] of (o.columns as unknown[]).entries()) {
      const k = `columns[${i}]`;
      if (!isObj(c)) throw fail(`"${k}" must be an object { name, type, convert_failures_to_missing? }.`, k);
      const bad = Object.keys(c).filter((x) => !["name", "type", "convert_failures_to_missing"].includes(x));
      if (bad.length) throw fail(`"${k}": unknown key${bad.length > 1 ? "s" : ""} ${bad.map((x) => `"${x}"`).join(", ")} (keys: name, type, convert_failures_to_missing).`, k);
      if (typeof c.name !== "string" || !c.name) throw fail(`"${k}.name" must be a column name.`, k);
      if (out.overrides[c.name]) throw fail(`"${k}": the column "${c.name}" is given twice.`, k);
      const type = oneOf(c.type, `${k}.type`, STORED_COLUMN_TYPES);
      const loss = c.convert_failures_to_missing === undefined ? false : bool(c.convert_failures_to_missing, `${k}.convert_failures_to_missing`);
      out.overrides[c.name] = { type, baseType: type, convertFailuresToMissing: loss };
    }
  }
  if (has("numeric_policy")) {
    const v = o.numeric_policy;
    const rule = (x: unknown, k: string, allowColumns: boolean) => {
      if (!isObj(x)) throw fail(`"${k}" must be an object.`, k);
      const bad = Object.keys(x).filter((y) => !["underflow", "excess", "invalid", ...(allowColumns ? ["columns"] : [])].includes(y));
      if (bad.length) throw fail(`"${k}": unknown key${bad.length > 1 ? "s" : ""} ${bad.map((y) => `"${y}"`).join(", ")}.`, k);
      const r: Record<string, boolean> = {};
      for (const y of ["underflow", "excess", "invalid"]) if (x[y] !== undefined) r[y] = bool(x[y], `${k}.${y}`);
      return r;
    };
    const g = rule(v, "numeric_policy", true);
    out.numeric.global = { ...out.numeric.global, ...g };
    if ((v as Record<string, unknown>).columns !== undefined) out.numeric.columns = perColumn((v as Record<string, unknown>).columns, "numeric_policy.columns", (x, k) => rule(x, k, false));
  }
  if (has("roles")) out.roles = perColumn(o.roles, "roles", (x, k) => oneOf(x, k, ROLES));
  if (has("target")) {
    if (typeof o.target !== "string" || !o.target) throw fail(`"target" must be a column name.`, "target");
    out.target = o.target;
  }
  if (has("id_column")) {
    if (typeof o.id_column !== "string" || !o.id_column) throw fail(`"id_column" must be a column name.`, "id_column");
    out.idColumn = o.id_column;
  }
  return out;
}
