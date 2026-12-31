/**
 * `Dataset.load` options: each is one setting of the import. Omitted (or `undefined`) means the
 * default (`defaultReadingOptions`: encoding, separator, header, decimal and thousands detected; rows of
 * unequal length padded with missing values). An explicit value is authoritative; `false`, `0`
 * and `""` are values.
 */
import { defaultReadingOptions, type ReadingOptions } from "../../../src/workflow/import";
import { IMPORT_ENCODINGS, type ImportEncoding } from "../../../src/preprocessing/import/encoding";
import { DATE_FORMATS, type DateFormatId } from "../../../src/preprocessing/import/dates";
import type { BooleanTokens as ImportTokens } from "../../../src/preprocessing/import/settings";
import type { NumericAffix, ThousandsSeparator } from "../../../src/preprocessing/import/number-format";
import type { StoredColumnType } from "../../../src/dataset/types";
import { ROLES, type Role } from "../../../src/dataset/roles";
import { OptionError } from "../internal/errors";
import { unknownNames } from "../internal/options";

export const STORED_COLUMN_TYPES: readonly StoredColumnType[] = ["Integer", "Float", "Boolean", "Categorical", "Text", "Date", "Datetime"];
const THOUSANDS: readonly ThousandsSeparator[] = [null, ",", ".", " ", "'"];

export interface ColumnTypeOption {
  name: string;
  type: StoredColumnType;
  /** Values that cannot be converted become missing (otherwise the load fails, listing the rows). */
  convertFailuresToMissing?: boolean;
}

/** The words read as true and as false. */
export interface BooleanTokens {
  trueTokens: string[];
  falseTokens: string[];
}

export interface DatasetLoadOptions {
  encoding?: "auto" | ImportEncoding;
  separator?: "auto" | string;
  quoteChar?: string;
  escapeChar?: string;
  header?: "auto" | "present" | "absent" | boolean;
  skipRows?: number;
  skipFooterRows?: number;
  commentPrefix?: string | null;
  trim?: boolean;
  decimal?: "auto" | "." | ",";
  thousands?: "auto" | ThousandsSeparator;
  missingTokens?: string[];
  columnMissingTokens?: Record<string, string[]>;
  booleanTokens?: "auto" | BooleanTokens;
  columnBooleanTokens?: Record<string, BooleanTokens>;
  numericAffixes?: "auto" | "off" | Record<string, NumericAffix>;
  dateFormat?: DateFormatId;
  columnDateFormats?: Record<string, DateFormatId>;
  /** Type of some columns, instead of the inferred one. */
  columns?: ColumnTypeOption[];
  /** Rows with more or fewer fields than the header: padded with missing values (default) or refused. */
  raggedPolicy?: "pad_missing" | "reject";
  /** The identifier column: its role becomes "id" (it is never deleted). */
  idColumn?: string;
  /** Numbers a double cannot hold exactly: accept them (all columns, or per column). */
  numericPolicy?: { underflow?: boolean; excess?: boolean; columns?: Record<string, { underflow?: boolean; excess?: boolean }> };
  /** Column roles by name (default: identifier-like columns "id", the others "feature"). */
  roles?: Record<string, Role>;
  /** The target column (its role becomes "target"). */
  target?: string;
}

/** What the importer is given. */
export interface MappedLoadOptions extends ReadingOptions {
  roles: Record<string, Role> | null;
  target: string | null;
  idColumn: string | null;
}

const KEYS: readonly string[] = [
  "encoding", "separator", "quoteChar", "escapeChar", "header", "skipRows", "skipFooterRows", "commentPrefix", "trim", "decimal", "thousands",
  "missingTokens", "columnMissingTokens", "booleanTokens", "columnBooleanTokens", "numericAffixes", "dateFormat", "columnDateFormats",
  "columns", "raggedPolicy", "idColumn", "numericPolicy", "roles", "target",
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
const tokens = (v: unknown, k: string): ImportTokens => {
  if (!isObj(v) || !v.trueTokens || !v.falseTokens || Object.keys(v).some((x) => x !== "trueTokens" && x !== "falseTokens")) throw fail(`"${k}" must be { trueTokens: [...], falseTokens: [...] }.`, k);
  return { true: strList(v.trueTokens, `${k}.trueTokens`), false: strList(v.falseTokens, `${k}.falseTokens`) };
};
const perColumn = <T>(v: unknown, k: string, each: (x: unknown, key: string) => T): Record<string, T> => {
  if (!isObj(v)) throw fail(`"${k}" must be an object { column: … }.`, k);
  return Object.fromEntries(Object.entries(v).map(([c, x]) => [c, each(x, `${k}.${c}`)]));
};

/** Check and map the options (unknown keys and invalid values throw OptionError). */
export function mapLoadOptions(input: unknown, extraKeys: readonly string[] = []): MappedLoadOptions {
  const out: MappedLoadOptions = { ...defaultReadingOptions(), roles: null, target: null, idColumn: null };
  const { settings } = out;
  if (input === undefined || input === null) return out;
  if (!isObj(input)) throw new OptionError(`${W}: options must be an object.`, {});
  const unknown = Object.keys(input).filter((k) => !KEYS.includes(k) && !extraKeys.includes(k));
  if (unknown.length) {
    const all = [...KEYS, ...extraKeys];
    throw new OptionError(
      `${W}: unknown option${unknown.length > 1 ? "s" : ""} ${unknownNames(unknown, all)}. Known options: ${all.join(", ")}.`,
      { unknown, known: all },
    );
  }
  const o = input as Record<string, unknown>;
  const has = (k: string) => o[k] !== undefined;

  if (has("encoding")) settings.encoding = oneOf(o.encoding, "encoding", ["auto", ...IMPORT_ENCODINGS] as const);
  if (has("separator")) {
    if (typeof o.separator !== "string" || o.separator === "") throw fail(`"separator" must be "auto" or a non-empty text (such as ",", ";", "\\t" or "|").`, "separator");
    settings.separator = o.separator;
  }
  if (has("quoteChar")) {
    if (typeof o.quoteChar !== "string" || [...o.quoteChar].length !== 1) throw fail(`"quoteChar" must be one character.`, "quoteChar");
    settings.quoteChar = o.quoteChar;
  }
  if (has("escapeChar")) {
    if (typeof o.escapeChar !== "string" || [...o.escapeChar].length !== 1) throw fail(`"escapeChar" must be one character.`, "escapeChar");
    settings.escapeChar = o.escapeChar;
  }
  if (has("header")) {
    const v = oneOf(o.header, "header", ["auto", "present", "absent", true, false] as const);
    settings.header = v === true ? "present" : v === false ? "absent" : v;
  }
  if (has("skipRows")) settings.skipRows = nonNegInt(o.skipRows, "skipRows");
  if (has("skipFooterRows")) settings.skipFooterRows = nonNegInt(o.skipFooterRows, "skipFooterRows");
  if (has("commentPrefix")) {
    if (o.commentPrefix !== null && typeof o.commentPrefix !== "string") throw fail(`"commentPrefix" must be a text or null.`, "commentPrefix");
    settings.commentPrefix = (o.commentPrefix as string | null) || null;
  }
  if (has("trim")) settings.trim = bool(o.trim, "trim");
  if (has("decimal")) settings.decimal = oneOf(o.decimal, "decimal", ["auto", ".", ","] as const);
  if (has("thousands")) settings.thousands = oneOf(o.thousands, "thousands", ["auto", ...THOUSANDS] as const);
  if (has("missingTokens")) settings.missingTokens = strList(o.missingTokens, "missingTokens");
  if (has("columnMissingTokens")) settings.columnMissingTokens = perColumn(o.columnMissingTokens, "columnMissingTokens", strList);
  if (has("booleanTokens")) settings.booleanTokens = o.booleanTokens === "auto" ? "auto" : tokens(o.booleanTokens, "booleanTokens");
  if (has("columnBooleanTokens")) settings.columnBooleanTokens = perColumn(o.columnBooleanTokens, "columnBooleanTokens", tokens);
  if (has("numericAffixes")) {
    const v = o.numericAffixes;
    if (v === "auto" || v === "off") settings.numericAffixes = v;
    else
      settings.numericAffixes = perColumn(v, "numericAffixes", (x, k) => {
        if (!isObj(x) || typeof x.prefix !== "string" || typeof x.suffix !== "string" || Object.keys(x).some((y) => y !== "prefix" && y !== "suffix")) throw fail(`"${k}" must be { prefix, suffix }.`, k);
        return { prefix: x.prefix, suffix: x.suffix };
      });
  }
  if (has("dateFormat")) settings.dateFormat = oneOf(o.dateFormat, "dateFormat", DATE_FORMATS);
  if (has("columnDateFormats")) settings.columnDateFormats = perColumn(o.columnDateFormats, "columnDateFormats", (x, k) => oneOf(x, k, DATE_FORMATS));
  if (has("raggedPolicy")) out.raggedPolicy = oneOf(o.raggedPolicy, "raggedPolicy", ["pad_missing", "reject"] as const);
  if (has("columns")) {
    if (!Array.isArray(o.columns)) throw fail(`"columns" must be a list of { name, type, convertFailuresToMissing? }.`, "columns");
    for (const [i, c] of (o.columns as unknown[]).entries()) {
      const k = `columns[${i}]`;
      if (!isObj(c)) throw fail(`"${k}" must be an object { name, type, convertFailuresToMissing? }.`, k);
      const bad = Object.keys(c).filter((x) => !["name", "type", "convertFailuresToMissing"].includes(x));
      if (bad.length) throw fail(`"${k}": unknown key${bad.length > 1 ? "s" : ""} ${unknownNames(bad, ["name", "type", "convertFailuresToMissing"])} (keys: name, type, convertFailuresToMissing).`, k);
      if (typeof c.name !== "string" || !c.name) throw fail(`"${k}.name" must be a column name.`, k);
      if (Object.hasOwn(out.overrides, c.name)) throw fail(`"${k}": the column "${c.name}" is given twice.`, k);
      const type = oneOf(c.type, `${k}.type`, STORED_COLUMN_TYPES);
      const loss = c.convertFailuresToMissing === undefined ? false : bool(c.convertFailuresToMissing, `${k}.convertFailuresToMissing`);
      out.overrides[c.name] = { type, convertFailuresToMissing: loss };
    }
  }
  if (has("numericPolicy")) {
    const v = o.numericPolicy;
    const rule = (x: unknown, k: string, allowColumns: boolean) => {
      if (!isObj(x)) throw fail(`"${k}" must be an object.`, k);
      const bad = Object.keys(x).filter((y) => !["underflow", "excess", ...(allowColumns ? ["columns"] : [])].includes(y));
      if (bad.length) throw fail(`"${k}": unknown key${bad.length > 1 ? "s" : ""} ${bad.map((y) => `"${y}"`).join(", ")}.`, k);
      const r: Record<string, boolean> = {};
      for (const y of ["underflow", "excess"]) if (x[y] !== undefined) r[y] = bool(x[y], `${k}.${y}`);
      return r;
    };
    const g = rule(v, "numericPolicy", true);
    out.numeric.global = { ...out.numeric.global, ...g };
    if ((v as Record<string, unknown>).columns !== undefined) out.numeric.columns = perColumn((v as Record<string, unknown>).columns, "numericPolicy.columns", (x, k) => rule(x, k, false));
  }
  if (has("roles")) out.roles = perColumn(o.roles, "roles", (x, k) => oneOf(x, k, ROLES));
  if (has("target")) {
    if (typeof o.target !== "string" || !o.target) throw fail(`"target" must be a column name.`, "target");
    out.target = o.target;
  }
  if (has("idColumn")) {
    if (typeof o.idColumn !== "string" || !o.idColumn) throw fail(`"idColumn" must be a column name.`, "idColumn");
    out.idColumn = o.idColumn;
  }
  // One character cannot have two meanings.
  const marks: Array<[string, unknown]> = [["separator", o.separator], ["quoteChar", o.quoteChar], ["commentPrefix", o.commentPrefix]];
  marks.forEach(([k, v], i) => {
    const twin = marks.slice(0, i).find(([, w]) => typeof v === "string" && v !== "" && w === v);
    if (twin) throw fail(`"${twin[0]}" and "${k}" are both ${JSON.stringify(v)}: give two different characters.`, k);
  });
  if (typeof o.decimal === "string" && o.decimal !== "auto" && o.decimal === o.thousands) throw fail(`"decimal" and "thousands" are both ${JSON.stringify(o.decimal)}: a number would be read in two ways.`, "thousands");
  return out;
}
