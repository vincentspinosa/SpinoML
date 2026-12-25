/** Categorical encodings (Audit 01 ENC-*), categories learned on training rows. */
import type { ColumnData } from "../../dataset/types";
import type { OperationSpec } from "../spec";
import type { ColumnSchema, DatasetSchema } from "../schema";
import { derivedId, gather, newColumn, py, pyList, rebuild, schemaInsertAfter, schemaRemove, schemaReplaceType, stringsOf, uniqueName } from "./util";

const ENCODABLE = ["Categorical", "Text", "Boolean", "Integer"] as const;

function counts(values: string[], valid: boolean[]): Map<string, number> {
  const m = new Map<string, number>();
  values.forEach((v, i) => valid[i] && m.set(v, (m.get(v) ?? 0) + 1));
  return m;
}

const byCodePoint = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);

// ── one-hot ────────────────────────────────────────────────────────────────

interface OneHotState {
  categories: string[];
  infrequent: string[];
  dropped: string | null;
  hasMissing: boolean;
}

const MISSING = "nan";

function oneHotColumns(name: string, st: OneHotState, missing: string): string[] {
  const out = st.categories.filter((c) => c !== st.dropped).map((c) => `${name}_${c}`);
  if (st.infrequent.length) out.push(`${name}_infrequent`);
  if (missing === "indicator" && st.hasMissing) out.push(`${name}_${MISSING}`);
  return out;
}

const oneHot: OperationSpec = {
  id: "one_hot",
  version: 1,
  family: "encode",
  label: "One-hot encode",
  doc: {
    summary: "One 0/1 column per training category. Options: drop a reference category, group infrequent categories, decide what unknown and missing values become.",
    formula: "Categories sorted by code point (sklearn order).",
    reference: "sklearn.preprocessing.OneHotEncoder(drop, min_frequency, handle_unknown)",
  },
  params: [
    { name: "drop", type: "enum", default: "none", choices: ["none", "first", "if_binary"], basic: true, doc: "Reference category for linear models (avoids collinearity)." },
    { name: "minFrequency", type: "int", default: null, nullable: true, min: 1, doc: "Categories seen fewer times in training go to <col>_infrequent." },
    { name: "handleUnknown", type: "enum", default: "error", choices: ["error", "ignore", "infrequent"], basic: true, doc: "New categories at apply time: fail, all zeros, or the infrequent column." },
    { name: "missing", type: "enum", default: "indicator", choices: ["indicator", "ignore", "error"], doc: "Missing values: own column, all zeros, or fail." },
  ],
  columns: { min: 1, types: ENCODABLE },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    return cols.map((c): OneHotState => {
      const s = gather(stringsOf(c), ctx.fitRows);
      const ok = gather(c.valid, ctx.fitRows);
      const cnt = counts(s, ok);
      let cats = [...cnt.keys()].sort(byCodePoint);
      let infrequent: string[] = [];
      const mf = p.minFrequency as number | null;
      if (mf) {
        infrequent = cats.filter((k) => cnt.get(k)! < mf);
        cats = cats.filter((k) => cnt.get(k)! >= mf);
      }
      const dropped = p.drop === "first" || (p.drop === "if_binary" && cats.length === 2 && !infrequent.length) ? (cats[0] ?? null) : null;
      if (p.missing === "error" && ok.some((v) => !v)) throw new Error(`Column "${c.meta.name}" has missing training values (missing = error).`);
      return { categories: cats, infrequent, dropped, hasMissing: ok.some((v) => !v) };
    });
  },
  async apply(ds, cols, p, state) {
    const st = state as OneHotState[];
    const insertAfter = new Map<string, ColumnData[]>();
    const remove = new Set<string>();
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    for (const c of cols) taken.delete(c.meta.name);
    const warnings: string[] = [];
    cols.forEach((c, k) => {
      const s = st[k]!;
      const vals = stringsOf(c);
      const known = new Set(s.categories);
      const infreq = new Set(s.infrequent);
      const unknown = new Set<string>();
      vals.forEach((v, i) => {
        if (c.valid[i] && !known.has(v) && !infreq.has(v)) unknown.add(v);
      });
      if (unknown.size && p.handleUnknown === "error") {
        throw new Error(`Column "${c.meta.name}" has categories unseen in training: ${[...unknown].slice(0, 5).join(", ")} (handleUnknown = error).`);
      }
      if (unknown.size) warnings.push(`"${c.meta.name}": ${unknown.size} unseen category(ies) encoded as ${p.handleUnknown === "infrequent" && s.infrequent.length ? "infrequent" : "all zeros"}.`);
      if (p.missing === "error" && c.valid.some((v) => !v)) throw new Error(`Column "${c.meta.name}" has missing values (missing = error).`);
      const names = oneHotColumns(c.meta.name, s, p.missing as string);
      const out: ColumnData[] = [];
      const ones = c.valid.map(() => true);
      for (const cat of s.categories) {
        if (cat === s.dropped) continue;
        out.push(newColumn(derivedId(c.meta.id, `oh:${cat}`), "", "Float", vals.map((v, i) => (c.valid[i] && v === cat ? 1 : 0)), ones));
      }
      if (s.infrequent.length) {
        const toInfreq = (v: string) => infreq.has(v) || (p.handleUnknown === "infrequent" && unknown.has(v));
        out.push(newColumn(derivedId(c.meta.id, "oh:~infrequent"), "", "Float", vals.map((v, i) => (c.valid[i] && toInfreq(v) ? 1 : 0)), ones));
      }
      if (p.missing === "indicator" && s.hasMissing) {
        out.push(newColumn(derivedId(c.meta.id, "oh:~nan"), "", "Float", c.valid.map((v) => (v ? 0 : 1)), ones));
      }
      out.forEach((col, j) => {
        const nm = uniqueName(names[j]!, taken);
        taken.add(nm);
        col.meta.name = nm;
      });
      insertAfter.set(c.meta.id, out);
      remove.add(c.meta.id);
    });
    return { dataset: await rebuild(ds, { insertAfter, remove }), warnings };
  },
  schemaEffect(schema, cols, p) {
    // Categories are only known on data: use the schema's categories when present.
    let next: DatasetSchema = schema;
    const warnings: string[] = [];
    const taken = new Set(schema.columns.map((c) => c.name));
    for (const c of cols) {
      taken.delete(c.name);
      if (!c.categories) {
        warnings.push(`"${c.name}": output columns depend on the training categories (known after the run).`);
        next = schemaRemove(next, [c.id]);
        continue;
      }
      const cats = [...c.categories].sort(byCodePoint);
      const keep = p.drop === "first" || (p.drop === "if_binary" && cats.length === 2) ? cats.slice(1) : cats;
      const extra: ColumnSchema[] = keep.map((cat) => {
        const nm = uniqueName(`${c.name}_${cat}`, taken);
        taken.add(nm);
        return { id: derivedId(c.id, `oh:${cat}`), name: nm, type: "Float", missingPct: 0 };
      });
      next = schemaRemove(schemaInsertAfter(next, c.id, extra), [c.id]);
    }
    return { schema: next, warnings };
  },
  codegen: (cols, p) => [
    "from sklearn.preprocessing import OneHotEncoder",
    `_cols = ${pyList(cols)}`,
    `_t = OneHotEncoder(drop=${p.drop === "none" ? "None" : py(p.drop as string)}, min_frequency=${p.minFrequency ?? "None"}, handle_unknown=${py(p.handleUnknown === "infrequent" ? "infrequent_if_exist" : (p.handleUnknown as string))}, sparse_output=False).fit(df.loc[is_train, _cols].astype(str))`,
    "df = pd.concat([df.drop(columns=_cols), pd.DataFrame(_t.transform(df[_cols].astype(str)), index=df.index, columns=_t.get_feature_names_out())], axis=1)",
  ],
};

// ── ordinal ────────────────────────────────────────────────────────────────

const ordinal: OperationSpec = {
  id: "encode_ordinal",
  version: 1,
  family: "encode",
  label: "Ordinal encode",
  doc: {
    summary: "Replace each category by its position 0, 1, 2… in a chosen order: code-point order, first appearance in training, or a custom order (e.g. low < medium < high). Also encodes a categorical target.",
    reference: "sklearn.preprocessing.OrdinalEncoder(categories, handle_unknown)",
  },
  params: [
    { name: "order", type: "enum", default: "lexical", choices: ["lexical", "appearance", "custom"], basic: true },
    { name: "categories", type: "list", items: "string", default: [], dependsOn: { name: "order", values: ["custom"] }, basic: true, doc: "Categories from lowest to highest." },
    { name: "handleUnknown", type: "enum", default: "error", choices: ["error", "missing"] },
  ],
  columns: { min: 1, types: ENCODABLE },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    return cols.map((c) => {
      if (p.order === "custom") {
        const cats = p.categories as string[];
        if (!cats.length || new Set(cats).size !== cats.length) throw new Error("Custom order: give each category once.");
        return cats;
      }
      const s = gather(stringsOf(c), ctx.fitRows);
      const ok = gather(c.valid, ctx.fitRows);
      const seen: string[] = [];
      const set = new Set<string>();
      s.forEach((v, i) => {
        if (ok[i] && !set.has(v)) {
          set.add(v);
          seen.push(v);
        }
      });
      return p.order === "lexical" ? seen.sort(byCodePoint) : seen;
    });
  },
  async apply(ds, cols, p, state) {
    const cats = state as string[][];
    const replace = new Map<string, ColumnData>();
    cols.forEach((c, k) => {
      const idx = new Map(cats[k]!.map((v, j) => [v, j]));
      const s = stringsOf(c);
      const values: number[] = [];
      const valid: boolean[] = [];
      s.forEach((v, i) => {
        if (!c.valid[i]) {
          values.push(0);
          valid.push(false);
          return;
        }
        const j = idx.get(v);
        if (j === undefined) {
          if (p.handleUnknown === "error") throw new Error(`"${c.meta.name}": category "${v}" not in the encoding.`);
          values.push(0);
          valid.push(false);
        } else {
          values.push(j);
          valid.push(true);
        }
      });
      const { categories: _c, ...meta } = c.meta;
      replace.set(c.meta.id, { meta: { ...meta, storedType: "Float", inferenceLabel: "Numeric" }, values, valid });
    });
    return { dataset: await rebuild(ds, { replace }), diagnostics: { categories: Object.fromEntries(cols.map((c, k) => [c.meta.name, cats[k]])) } };
  },
  schemaEffect: (schema, cols) => ({ schema: schemaReplaceType(schema, cols.map((c) => c.id), "Float") }),
  codegen: (cols, p) => [
    "from sklearn.preprocessing import OrdinalEncoder",
    `_cols = ${pyList(cols)}`,
    `_t = OrdinalEncoder(${p.order === "custom" ? `categories=[${JSON.stringify(p.categories)}] * len(_cols), ` : ""}handle_unknown=${p.handleUnknown === "missing" ? '"use_encoded_value", unknown_value=np.nan' : '"error"'}).fit(df.loc[is_train, _cols].astype(str))`,
    "df[_cols] = _t.transform(df[_cols].astype(str))",
  ],
};

// ── frequency / rare / recode ─────────────────────────────────────────────

const frequency: OperationSpec = {
  id: "frequency_encode",
  version: 1,
  family: "encode",
  label: "Frequency / count encode",
  doc: { summary: "Replace each category by its training count or share; unseen categories → 0.", formula: "count(c) or count(c) / n_train" },
  params: [{ name: "output", type: "enum", default: "frequency", choices: ["frequency", "count"], basic: true }],
  columns: { min: 1, types: ENCODABLE },
  kind: "fitted",
  fit(_ds, cols, _p, ctx) {
    return cols.map((c) => {
      const s = gather(stringsOf(c), ctx.fitRows);
      const ok = gather(c.valid, ctx.fitRows);
      return { n: ok.filter(Boolean).length, counts: Object.fromEntries(counts(s, ok)) };
    });
  },
  async apply(ds, cols, p, state) {
    const st = state as Array<{ n: number; counts: Record<string, number> }>;
    const replace = new Map<string, ColumnData>();
    cols.forEach((c, k) => {
      const { n, counts: cnt } = st[k]!;
      const values = stringsOf(c).map((v, i) => {
        if (!c.valid[i]) return 0;
        const x = cnt[v] ?? 0;
        return p.output === "count" ? x : n ? x / n : 0;
      });
      const { categories: _c, ...meta } = c.meta;
      replace.set(c.meta.id, { meta: { ...meta, storedType: "Float", inferenceLabel: "Numeric" }, values, valid: [...c.valid] });
    });
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema, cols) => ({ schema: schemaReplaceType(schema, cols.map((c) => c.id), "Float") }),
  codegen: (cols, p) =>
    cols.map((c) => `df[${py(c)}] = df[${py(c)}].map(df.loc[is_train, ${py(c)}].value_counts(normalize=${p.output === "frequency" ? "True" : "False"})).fillna(0)`),
};

const rareGroup: OperationSpec = {
  id: "rare_group",
  version: 1,
  family: "encode",
  label: "Group rare categories",
  doc: { summary: "Replace categories rarer than a threshold in training (and unseen ones) by a single label.", notes: "Use before one-hot to limit the number of columns." },
  params: [
    { name: "minCount", type: "int", default: 10, min: 1, basic: true },
    { name: "label", type: "string", default: "Other", basic: true },
  ],
  columns: { min: 1, types: ["Categorical", "Text"] },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    return cols.map((c) => {
      const cnt = counts(gather(stringsOf(c), ctx.fitRows), gather(c.valid, ctx.fitRows));
      return [...cnt.entries()].filter(([, n]) => n >= (p.minCount as number)).map(([v]) => v);
    });
  },
  async apply(ds, cols, p, state) {
    const keep = state as string[][];
    const replace = new Map<string, ColumnData>();
    cols.forEach((c, k) => {
      const ok = new Set(keep[k]);
      const lab = p.label as string;
      const values = stringsOf(c).map((v, i) => (!c.valid[i] ? "" : ok.has(v) ? v : lab));
      const cats = c.meta.categories ? [...c.meta.categories.filter((v) => ok.has(v)), ...(values.some((v, i) => c.valid[i] && v === lab) ? [lab] : [])] : undefined;
      replace.set(c.meta.id, { meta: { ...c.meta, storedType: "Categorical", ...(cats ? { categories: [...new Set(cats)] } : {}) }, values, valid: [...c.valid] });
    });
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema, cols) => ({
    schema: { ...schema, columns: schema.columns.map((c) => (cols.some((x) => x.id === c.id) ? (() => { const { categories: _c, cardinality: _k, ...r } = c; return { ...r, type: "Categorical" as const }; })() : c)) },
  }),
  codegen: (cols, p) =>
    cols.map((c) => `_vc = df.loc[is_train, ${py(c)}].value_counts(); df[${py(c)}] = df[${py(c)}].where(df[${py(c)}].isin(_vc[_vc >= ${p.minCount}].index) | df[${py(c)}].isna(), ${py(p.label as string)})`),
};

const recode: OperationSpec = {
  id: "recode",
  version: 1,
  family: "encode",
  label: "Recode / merge categories",
  doc: { summary: 'Rename or merge categories with a mapping like "Fr=>France". Unmapped values are kept.' },
  params: [{ name: "mapping", type: "list", items: "string", default: [], basic: true, doc: 'Entries "old=>new".' }],
  columns: { min: 1, types: ["Categorical", "Text"] },
  kind: "stateless",
  async apply(ds, cols, p) {
    const map = new Map<string, string>();
    for (const e of p.mapping as string[]) {
      const k = e.indexOf("=>");
      if (k < 0) throw new Error(`Mapping entry "${e}" must look like old=>new.`);
      map.set(e.slice(0, k), e.slice(k + 2));
    }
    const replace = new Map<string, ColumnData>();
    for (const c of cols) {
      const values = stringsOf(c).map((v, i) => (c.valid[i] ? (map.get(v) ?? v) : ""));
      const meta = c.meta.categories ? { ...c.meta, categories: [...new Set(c.meta.categories.map((v) => map.get(v) ?? v))] } : c.meta;
      replace.set(c.meta.id, { meta, values, valid: [...c.valid] });
    }
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (cols, p) => {
    const m = Object.fromEntries((p.mapping as string[]).map((e) => [e.split("=>")[0], e.split("=>").slice(1).join("=>")]));
    return [`_map = ${JSON.stringify(m)}`, ...cols.map((c) => `df[${py(c)}] = df[${py(c)}].replace(_map)`)];
  },
};

export const encodeOps: OperationSpec[] = [oneHot, ordinal, frequency, rareGroup, recode];
