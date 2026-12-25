/** Text operations (Audit 01 TEXT-*). P-D5: one text_match replaces six text tests. */
import type { ColumnData } from "../../dataset/types";
import type { OperationSpec } from "../spec";
import type { ColumnSchema, DatasetSchema } from "../schema";
import { derivedId, newColumn, py, pyList, rebuild, schemaInsertAfter, stringsOf, uniqueName } from "./util";

const TEXTUAL = ["Categorical", "Text"] as const;

/** Derived-column op: one new column per selected column, inserted after it. */
function derive(args: {
  id: string;
  label: string;
  doc: OperationSpec["doc"];
  params: OperationSpec["params"];
  suffix: string;
  type: "Float" | "Boolean" | "Text";
  compute: (s: string[], valid: boolean[], p: Record<string, unknown>) => { values: unknown[]; valid: boolean[] };
  codegen: OperationSpec["codegen"];
}): OperationSpec {
  const nameOf = (col: string, taken: Set<string>) => {
    const n = uniqueName(`${col}_${args.suffix}`, taken);
    taken.add(n);
    return n;
  };
  return {
    id: args.id,
    version: 1,
    family: "text",
    label: args.label,
    doc: args.doc,
    params: args.params,
    columns: { min: 1, types: TEXTUAL },
    kind: "stateless",
    async apply(ds, cols, p) {
      const taken = new Set(ds.columns.map((c) => c.meta.name));
      const insertAfter = new Map<string, ColumnData[]>();
      for (const c of cols) {
        const r = args.compute(stringsOf(c), c.valid, p);
        insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, args.suffix), nameOf(c.meta.name, taken), args.type, r.values as ColumnData["values"], r.valid)]);
      }
      return { dataset: await rebuild(ds, { insertAfter }) };
    },
    schemaEffect(schema, cols) {
      const taken = new Set(schema.columns.map((c) => c.name));
      let next: DatasetSchema = schema;
      for (const c of cols) {
        const col: ColumnSchema = { id: derivedId(c.id, args.suffix), name: nameOf(c.name, taken), type: args.type };
        next = schemaInsertAfter(next, c.id, [col]);
      }
      return { schema: next };
    },
    ...(args.codegen ? { codegen: args.codegen } : {}),
  };
}

/** A character has case when its lower and upper forms differ (Python's "cased"). */
const cased = (ch: string) => ch.toLowerCase() !== ch.toUpperCase();

/** Unicode title case of one character (JavaScript has none): digraphs map to their title form, and a multi-letter upper case keeps only its first letter upper (ß → Ss, ﬁ → Fi). */
const TITLE_DIGRAPHS: Record<string, string> = { "\u01c4": "\u01c5", "\u01c5": "\u01c5", "\u01c6": "\u01c5", "\u01c7": "\u01c8", "\u01c8": "\u01c8", "\u01c9": "\u01c8", "\u01ca": "\u01cb", "\u01cb": "\u01cb", "\u01cc": "\u01cb", "\u01f1": "\u01f2", "\u01f2": "\u01f2", "\u01f3": "\u01f2" };
function titleChar(ch: string): string {
  const d = TITLE_DIGRAPHS[ch];
  if (d) return d;
  const up = [...ch.toUpperCase()];
  return up.length > 1 ? up[0]! + up.slice(1).join("").toLowerCase() : up.join("");
}

/** str methods with Python's semantics (code points; title: upper after an uncased character). */
export function caseMap(mode: string): (s: string) => string {
  switch (mode) {
    case "trim":
      return (s) => s.trim();
    case "lstrip":
      return (s) => s.trimStart();
    case "rstrip":
      return (s) => s.trimEnd();
    case "lower":
      return (s) => s.toLowerCase();
    case "upper":
      return (s) => s.toUpperCase();
    case "title":
      return (s) => {
        const a = [...s];
        let out = "";
        let prev = false;
        a.forEach((ch, k) => {
          const c = cased(ch);
          // Final sigma: a capital sigma ending a word lowers to ς (as Python's str.lower in context).
          const lower = ch === "\u03a3" && !(k + 1 < a.length && cased(a[k + 1]!)) ? "\u03c2" : ch.toLowerCase();
          out += c ? (prev ? lower : titleChar(ch)) : ch;
          prev = c;
        });
        return out;
      };
    case "capitalize":
      return (s) => {
        const [first] = [...s];
        // Lowered as a whole (the final-sigma rule sees the first character), then the first replaced.
        return first === undefined ? "" : titleChar(first) + s.toLowerCase().slice(first.toLowerCase().length);
      };
    case "swapcase":
      return (s) => {
        let out = "";
        for (const ch of s) out += ch !== ch.toLowerCase() ? ch.toLowerCase() : ch !== ch.toUpperCase() ? ch.toUpperCase() : ch;
        return out;
      };
    default:
      throw new Error(`Unknown text case mode "${mode}".`);
  }
}

function matcher(p: Record<string, unknown>): (s: string) => boolean {
  const cs = !!p.caseSensitive;
  const norm = (s: string) => (cs ? s : s.toLowerCase());
  const v = norm(String(p.value ?? ""));
  switch (p.mode) {
    case "equals":
      return (s) => norm(s) === v;
    case "in_list": {
      const set = new Set((p.values as string[]).map(norm));
      return (s) => set.has(norm(s));
    }
    case "prefix":
      return (s) => norm(s).startsWith(v);
    case "suffix":
      return (s) => norm(s).endsWith(v);
    case "contains":
      return (s) => norm(s).includes(v);
    default: {
      const re = new RegExp(String(p.value ?? ""), cs ? "u" : "iu");
      return (s) => re.test(s);
    }
  }
}

function inPlace(args: {
  id: string;
  label: string;
  doc: OperationSpec["doc"];
  params: OperationSpec["params"];
  map: (p: Record<string, unknown>) => (s: string) => string;
  codegen: OperationSpec["codegen"];
}): OperationSpec {
  return {
    id: args.id,
    version: 1,
    family: "text",
    label: args.label,
    doc: args.doc,
    params: args.params,
    columns: { min: 1, types: TEXTUAL },
    kind: "stateless",
    async apply(ds, cols, p) {
      const f = args.map(p);
      const replace = new Map<string, ColumnData>();
      for (const c of cols) {
        const values = stringsOf(c).map((s, i) => (c.valid[i] ? f(s) : ""));
        const meta = c.meta.categories ? { ...c.meta, categories: [...new Set(c.meta.categories.map(f))] } : c.meta;
        replace.set(c.meta.id, { meta, values, valid: [...c.valid] });
      }
      return { dataset: await rebuild(ds, { replace }) };
    },
    schemaEffect: (schema, cols) => ({
      schema: { ...schema, columns: schema.columns.map((c) => (cols.some((x) => x.id === c.id) ? (() => { const { categories: _c, cardinality: _k, ...r } = c; return r; })() : c)) },
    }),
    ...(args.codegen ? { codegen: args.codegen } : {}),
  };
}

const textConcat: OperationSpec = {
  id: "text_concat",
  version: 1,
  family: "text",
  label: "Concatenate text columns",
  doc: { summary: "Join the selected columns into one text column with a separator. A missing input gives a missing result unless skipMissing." },
  params: [
    { name: "separator", type: "string", default: " ", basic: true },
    { name: "name", type: "string", default: "combined", basic: true },
    { name: "skipMissing", type: "bool", default: false },
  ],
  columns: { min: 2 },
  kind: "stateless",
  async apply(ds, cols, p) {
    const s = cols.map(stringsOf);
    const values: string[] = [];
    const valid: boolean[] = [];
    for (let i = 0; i < ds.rowIds.length; i++) {
      const parts = cols.map((c, k) => (c.valid[i] ? s[k]![i]! : null));
      if (parts.some((x) => x === null) && !p.skipMissing) {
        values.push("");
        valid.push(false);
      } else {
        values.push(parts.filter((x) => x !== null).join(p.separator as string));
        valid.push(true);
      }
    }
    const name = uniqueName(p.name as string, ds.columns.map((c) => c.meta.name));
    const col = newColumn(derivedId(cols[0]!.meta.id, "concat"), name, "Text", values, valid);
    return { dataset: await rebuild(ds, { insertAfter: new Map([["", [col]]]) }) };
  },
  schemaEffect(schema, cols, p) {
    const name = uniqueName(p.name as string, schema.columns.map((c) => c.name));
    return { schema: { ...schema, columns: [...schema.columns, { id: derivedId(cols[0]!.id, "concat"), name, type: "Text" }] } };
  },
  codegen: (cols, p) => [`df[${py(p.name as string)}] = df[${pyList(cols)}].astype(str).agg(${py(p.separator as string)}.join, axis=1)`],
};

export const textOps: OperationSpec[] = [
  derive({
    id: "text_match",
    label: "Text match (0/1)",
    doc: {
      summary: "New true/false column: the text equals a value, is in a list, starts / ends with, contains, or matches a regular expression.",
      notes: "Replaces the former equals / in list / prefix / suffix / contains operations (P-D5). Missing text → missing result.",
    },
    params: [
      { name: "mode", type: "enum", default: "contains", choices: ["equals", "in_list", "prefix", "suffix", "contains", "regex"], basic: true },
      { name: "value", type: "string", default: "", basic: true, dependsOn: { name: "mode", values: ["equals", "prefix", "suffix", "contains", "regex"] } },
      { name: "values", type: "list", items: "string", default: [], dependsOn: { name: "mode", values: ["in_list"] }, basic: true },
      { name: "caseSensitive", type: "bool", default: false },
    ],
    suffix: "match",
    type: "Boolean",
    compute: (s, valid, p) => {
      const m = matcher(p);
      return { values: s.map((x, i) => (valid[i] ? m(x) : false)), valid: [...valid] };
    },
    codegen: (cols, p) =>
      cols.map((c) => {
        const col = `df[${py(c)}].astype("string")`;
        const cs = p.caseSensitive ? "" : ".str.lower()";
        const v = py(p.caseSensitive ? String(p.value) : String(p.value).toLowerCase());
        const expr =
          p.mode === "equals" ? `${col}${cs} == ${v}`
          : p.mode === "in_list" ? `${col}${cs}.isin(${JSON.stringify((p.values as string[]).map((x) => (p.caseSensitive ? x : x.toLowerCase())))})`
          : p.mode === "prefix" ? `${col}${cs}.str.startswith(${v})`
          : p.mode === "suffix" ? `${col}${cs}.str.endswith(${v})`
          : p.mode === "contains" ? `${col}${cs}.str.contains(${v}, regex=False)`
          : `${col}.str.contains(${py(String(p.value))}, regex=True, case=${p.caseSensitive ? "True" : "False"})`;
        return `df[${py(`${c}_match`)}] = ${expr}`;
      }),
  }),
  derive({
    id: "text_length",
    label: "Text length",
    doc: { summary: "Number of characters (Unicode code points) of each value." },
    params: [],
    suffix: "length",
    type: "Float",
    compute: (s, valid) => ({ values: s.map((x, i) => (valid[i] ? [...x].length : 0)), valid: [...valid] }),
    codegen: (cols) => cols.map((c) => `df[${py(`${c}_length`)}] = df[${py(c)}].str.len()`),
  }),
  derive({
    id: "text_split_part",
    label: "Split and take a part",
    doc: { summary: "Split on a delimiter and keep part number k (1 = first, −1 = last). Out of range → missing." },
    params: [
      { name: "delimiter", type: "string", default: ",", basic: true },
      { name: "part", type: "int", default: 1, basic: true },
    ],
    suffix: "part",
    type: "Text",
    compute: (s, valid, p) => {
      if ((p.part as number) === 0) throw new Error("part cannot be 0 (1 = the first part, −1 = the last).");
      const out: string[] = [];
      const ok: boolean[] = [];
      s.forEach((x, i) => {
        const parts = x.split(p.delimiter as string);
        const k = p.part as number;
        const j = k > 0 ? k - 1 : parts.length + k;
        const v = valid[i] && k !== 0 && j >= 0 && j < parts.length ? parts[j]! : null;
        out.push(v ?? "");
        ok.push(v !== null);
      });
      return { values: out, valid: ok };
    },
    codegen: (cols, p) => cols.map((c) => `df[${py(`${c}_part`)}] = df[${py(c)}].str.split(${py(p.delimiter as string)}).str[${(p.part as number) > 0 ? (p.part as number) - 1 : p.part}]`),
  }),
  derive({
    id: "text_extract",
    label: "Extract with a regular expression",
    doc: { summary: "Keep the first match of a regular expression (or one of its groups). No match → missing." },
    params: [
      { name: "pattern", type: "string", default: "(\\d+)", basic: true },
      { name: "group", type: "int", default: 1, min: 0, doc: "0 = whole match." },
    ],
    suffix: "extract",
    type: "Text",
    compute: (s, valid, p) => {
      const re = new RegExp(p.pattern as string, "u");
      const out: string[] = [];
      const ok: boolean[] = [];
      s.forEach((x, i) => {
        const m = valid[i] ? re.exec(x) : null;
        const v = m ? m[p.group as number] : undefined;
        out.push(v ?? "");
        ok.push(v !== undefined);
      });
      return { values: out, valid: ok };
    },
    codegen: (cols, p) => cols.map((c) => `df[${py(`${c}_extract`)}] = df[${py(c)}].str.extract(${py(p.group === 0 ? `(${p.pattern})` : (p.pattern as string))}, expand=False)`),
  }),
  inPlace({
    id: "text_case",
    label: "Trim / change case",
    doc: {
      summary: "Trim whitespace (both ends, start or end), lower case, upper case, title case (each word starts upper case), capitalize (first character upper case, the rest lower case) or swap case (locale-independent).",
      reference: "pandas Series.str.strip / lstrip / rstrip / lower / upper / title / capitalize / swapcase",
    },
    params: [{ name: "mode", type: "enum", default: "trim", choices: ["trim", "lstrip", "rstrip", "lower", "upper", "title", "capitalize", "swapcase"], basic: true }],
    map: (p) => caseMap(p.mode as string),
    codegen: (cols, p) => cols.map((c) => `df[${py(c)}] = df[${py(c)}].str.${p.mode === "trim" ? "strip" : p.mode}()`),
  }),
  inPlace({
    id: "text_replace",
    label: "Replace text",
    doc: { summary: "Replace every occurrence of a literal text or regular expression." },
    params: [
      { name: "find", type: "string", default: "", basic: true },
      { name: "replaceWith", type: "string", default: "", basic: true },
      { name: "regex", type: "bool", default: false },
    ],
    map: (p) => {
      const find = p.find as string;
      if (!find) throw new Error("Replace text: “find” cannot be empty.");
      return p.regex ? (s) => s.replace(new RegExp(find, "gu"), p.replaceWith as string) : (s) => s.split(find).join(p.replaceWith as string);
    },
    codegen: (cols, p) => cols.map((c) => `df[${py(c)}] = df[${py(c)}].str.replace(${py(p.find as string)}, ${py(p.replaceWith as string)}, regex=${p.regex ? "True" : "False"})`),
  }),
  textConcat,
];
