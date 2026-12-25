/** Structure operations (Audit 01 STRUCT-*): columns, types, rows, expressions. */
import type { ColumnData, StoredColumnType } from "../../dataset/types";
import { compareCodePoints } from "../../preprocessing/ops/structural";
import { evaluateExpression, prepareExpression } from "../../preprocessing/expression";
import { fisherYatesIndices } from "../../preprocessing/splits/prng-shuffle";
import { bootstrapIndexBatches } from "../../engine/stats-api";
import type { OperationSpec } from "../spec";
import type { DatasetSchema } from "../schema";
import { newColumn, numericOf, py, pyList, rebuild, schemaRemove, stringsOf, uniqueName } from "./util";
import { seedOf } from "../../core/params";
import { FACTORY_SAMPLE } from "../../preprocessing/ops/table-struct";
import type { Role } from "../../workspace/roles";

const KEEP_ROLES: ReadonlySet<Role> = new Set(["target", "id", "group", "time", "weight", "stratify"]);

const keepColumns: OperationSpec = {
  id: "keep_columns",
  version: 1,
  family: "structure",
  label: "Keep columns",
  doc: { summary: "Keep the selected feature columns and drop the other features. Columns with a role (target, id, group, time, weight, stratify) are always kept." },
  params: [],
  columns: { min: 1 },
  kind: "stateless",
  async apply(ds, cols, _p, _s, ctx) {
    const keep = new Set(cols.map((c) => c.meta.id));
    const remove = new Set(ds.columns.filter((c) => !keep.has(c.meta.id) && !KEEP_ROLES.has(ctx.roles[c.meta.id] ?? "feature")).map((c) => c.meta.id));
    return { dataset: await rebuild(ds, { remove }) };
  },
  schemaEffect(schema, cols, _p, roles) {
    const keep = new Set(cols.map((c) => c.id));
    return { schema: schemaRemove(schema, schema.columns.filter((c) => !keep.has(c.id) && !KEEP_ROLES.has(roles[c.id] ?? "feature")).map((c) => c.id)) };
  },
  codegen: (cols) => [`df = df[${pyList(cols)} + [c for c in df.columns if c in ROLE_COLUMNS]]  # ROLE_COLUMNS: target / id / group … columns`],
};

const dropColumns: OperationSpec = {
  id: "drop_columns",
  version: 1,
  family: "structure",
  label: "Drop columns",
  doc: { summary: "Remove the selected columns." },
  params: [],
  columns: { min: 1 },
  kind: "stateless",
  async apply(ds, cols) {
    return { dataset: await rebuild(ds, { remove: new Set(cols.map((c) => c.meta.id)) }) };
  },
  schemaEffect: (schema, cols) => ({ schema: schemaRemove(schema, cols.map((c) => c.id)) }),
  codegen: (cols) => [`df = df.drop(columns=${pyList(cols)})`],
};

/**
 * "Delete ID column" (MVP plan 4.3, D1 / D6): one column removed by its position (1 = first).
 * Pre-filled with the column Import flagged as a likely ID; the step editor shows the name the
 * index points to. Stateless, so it runs before the split, on every part alike.
 */
const dropColumnByIndex: OperationSpec = {
  id: "drop_column_by_index",
  version: 1,
  family: "structure",
  label: "Delete ID column",
  doc: {
    summary: "Remove one column, given by its position (1 = the first column). Used for identifier columns (row numbers, codes), which carry no information for a model.",
    reference: "pandas: df.drop(columns=df.columns[index - 1])",
    notes: "The position is counted in the data this step receives (after the steps above it). On new data the column at the same position is removed.",
  },
  params: [{ name: "index", type: "int", default: 1, min: 1, basic: true, label: "Column index (1 = first)", doc: "Position of the column to delete, counted from 1 in the data this step receives." }],
  columns: null,
  kind: "stateless",
  async apply(ds, _cols, p) {
    const i = Number(p.index);
    if (!Number.isInteger(i) || i < 1 || i > ds.columns.length) throw new Error(`Column index ${p.index} is outside 1–${ds.columns.length}.`);
    return { dataset: await rebuild(ds, { remove: new Set([ds.columns[i - 1]!.meta.id]) }) };
  },
  schemaEffect(schema, _cols, p, roles) {
    const i = Number(p.index);
    if (!Number.isInteger(i) || i < 1 || i > schema.columns.length) {
      return { schema, errors: [`Column index ${p.index} is outside 1–${schema.columns.length}: the data here has ${schema.columns.length} column(s).`] };
    }
    const c = schema.columns[i - 1]!;
    if (roles[c.id] === "target") return { schema, errors: [`Column ${i} is "${c.name}", the target: it cannot be deleted here.`] };
    return { schema: schemaRemove(schema, [c.id]) };
  },
  codegen: (_cols, p) => [`df = df.drop(columns=df.columns[${Number(p.index) - 1}])`],
};

const renameColumn: OperationSpec = {
  id: "rename_column",
  version: 1,
  family: "structure",
  label: "Rename a column",
  doc: { summary: "Give one column a new (unique) name." },
  params: [{ name: "newName", type: "string", default: "", basic: true }],
  columns: { min: 1, max: 1 },
  kind: "stateless",
  async apply(ds, cols, p) {
    const n = (p.newName as string).trim();
    if (!n) throw new Error("New name cannot be empty.");
    if (ds.columns.some((c) => c.meta.name === n && c.meta.id !== cols[0]!.meta.id)) throw new Error(`A column is already named "${n}".`);
    const c = cols[0]!;
    return { dataset: await rebuild(ds, { replace: new Map([[c.meta.id, { ...c, meta: { ...c.meta, name: n } }]]) }) };
  },
  schemaEffect(schema, cols, p) {
    const n = (p.newName as string).trim();
    const errors = !n ? ["New name cannot be empty."] : schema.columns.some((c) => c.name === n && c.id !== cols[0]!.id) ? [`A column is already named "${n}".`] : [];
    return { schema: { ...schema, columns: schema.columns.map((c) => (c.id === cols[0]!.id ? { ...c, name: n } : c)) }, errors };
  },
  codegen: (cols, p) => [`df = df.rename(columns={${py(cols[0]!)}: ${py(p.newName as string)}})`],
};

const CASTABLE: StoredColumnType[] = ["Float", "Integer", "Boolean", "Categorical", "Text"];

function castColumn(c: ColumnData, to: StoredColumnType): { col: ColumnData; failures: number } {
  const n = c.values.length;
  const valid = [...c.valid];
  let failures = 0;
  const strs = stringsOf(c);
  const meta = (() => {
    const { categories: _c, numericAffix: _a, ...m } = c.meta;
    return { ...m, storedType: to };
  })();
  if (to === "Text" || to === "Categorical") {
    const values = strs.map((s, i) => (valid[i] ? s : ""));
    const cats = to === "Categorical" ? [...new Set(values.filter((_, i) => valid[i]))] : undefined;
    return { col: { meta: { ...meta, ...(cats ? { categories: cats } : {}) }, values, valid }, failures };
  }
  if (to === "Boolean") {
    const T = new Set(["true", "1", "yes", "t", "y"]);
    const F = new Set(["false", "0", "no", "f", "n"]);
    const values = strs.map((s, i) => {
      if (!valid[i]) return false;
      const k = s.trim().toLowerCase();
      if (T.has(k)) return true;
      if (F.has(k)) return false;
      valid[i] = false;
      failures++;
      return false;
    });
    return { col: { meta, values, valid }, failures };
  }
  const isNum = c.meta.storedType === "Float" || c.meta.storedType === "Integer" || c.meta.storedType === "Boolean";
  const nums = isNum ? numericOf(c).values : strs.map((s) => (s.trim() === "" ? NaN : Number(s.trim())));
  if (to === "Float") {
    const values = nums.map((v, i) => {
      if (!valid[i]) return 0;
      if (Number.isNaN(v)) {
        valid[i] = false;
        failures++;
        return 0;
      }
      return v;
    });
    return { col: { meta, values, valid }, failures };
  }
  // Integer: exact integers only (1.5 is a failure, not a silent truncation).
  const values: bigint[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = nums[i]!;
    if (!valid[i]) values[i] = 0n;
    else if (!Number.isInteger(v)) {
      valid[i] = false;
      failures++;
      values[i] = 0n;
    } else values[i] = BigInt(v);
  }
  return { col: { meta, values, valid }, failures };
}

const cast: OperationSpec = {
  id: "cast",
  version: 1,
  family: "structure",
  label: "Change type",
  doc: {
    summary: "Convert columns to another type. Values that cannot convert become missing and are counted (or the step fails if not allowed).",
    notes: "Integer accepts exact integers only: 1.5 is a failure, not a truncation.",
  },
  params: [
    { name: "to", type: "enum", default: "Float", choices: CASTABLE, basic: true },
    { name: "failuresToMissing", type: "bool", default: false, basic: true, doc: "Allow values that cannot convert to become missing." },
  ],
  columns: { min: 1 },
  kind: "stateless",
  async apply(ds, cols, p) {
    const replace = new Map<string, ColumnData>();
    const report: Record<string, number> = {};
    for (const c of cols) {
      const r = castColumn(c, p.to as StoredColumnType);
      if (r.failures && !p.failuresToMissing) {
        throw new Error(`${r.failures} value(s) of "${c.meta.name}" cannot become ${p.to}. Allow conversion failures to missing, or fix the values.`);
      }
      report[c.meta.name] = r.failures;
      replace.set(c.meta.id, r.col);
    }
    const warn = Object.entries(report).filter(([, n]) => n > 0).map(([k, n]) => `"${k}": ${n} value(s) set missing by the conversion.`);
    return { dataset: await rebuild(ds, { replace }), warnings: warn, diagnostics: { failures: report } };
  },
  schemaEffect: (schema, cols, p) => ({
    schema: { ...schema, columns: schema.columns.map((c) => (cols.some((x) => x.id === c.id) ? (() => { const { categories: _c, ...r } = c; return { ...r, type: p.to as StoredColumnType }; })() : c)) },
  }),
  codegen: (cols, p) => {
    const t = { Float: "float", Integer: '"Int64"', Boolean: '"boolean"', Categorical: '"category"', Text: '"string"' }[p.to as string];
    return p.to === "Float" || p.to === "Integer"
      ? cols.map((c) => `df[${py(c)}] = pd.to_numeric(df[${py(c)}], errors=${p.failuresToMissing ? '"coerce"' : '"raise"'})${p.to === "Integer" ? '.astype("Int64")' : ""}`)
      : [`df[${pyList(cols)}] = df[${pyList(cols)}].astype(${t})`];
  },
};

const sortRowsOp: OperationSpec = {
  id: "sort_rows",
  version: 1,
  family: "structure",
  label: "Sort rows",
  doc: { summary: "Stable sort by the selected columns, taken in table column order (the leftmost selected column is the primary key). Missing values last (or first); text in code-point order.", reference: 'pandas.DataFrame.sort_values(kind="stable", na_position="last" | "first")' },
  params: [
    { name: "descending", type: "list", items: "string", default: [], doc: "Names of the columns to sort descending." },
    { name: "naPosition", type: "enum", default: "last", choices: ["last", "first"], doc: "Where missing values go." },
  ],
  columns: { min: 1 },
  kind: "stateless",
  async apply(ds, cols, p) {
    const desc = new Set(p.descending as string[]);
    const keyCols = cols.map((c) => ({ c, asc: !desc.has(c.meta.name), num: c.meta.storedType === "Float" || c.meta.storedType === "Integer" || c.meta.storedType === "Boolean" }));
    const nums = keyCols.map((k) => (k.num ? numericOf(k.c).values : null));
    const strs = keyCols.map((k) => (k.num ? null : stringsOf(k.c)));
    const order = ds.rowIds.map((_, i) => i);
    order.sort((a, b) => {
      for (let k = 0; k < keyCols.length; k++) {
        const { c, asc } = keyCols[k]!;
        const ma = !c.valid[a];
        const mb = !c.valid[b];
        if (ma !== mb) return (ma ? 1 : -1) * (p.naPosition === "first" ? -1 : 1);
        if (ma) continue;
        let cmp = 0;
        if (nums[k]) cmp = nums[k]![a]! < nums[k]![b]! ? -1 : nums[k]![a]! > nums[k]![b]! ? 1 : 0;
        else if (c.meta.storedType === "Datetime") cmp = Math.sign((c.values[a] as { epochMs: number }).epochMs - (c.values[b] as { epochMs: number }).epochMs);
        else cmp = compareCodePoints(strs[k]![a]!, strs[k]![b]!);
        if (cmp) return asc ? cmp : -cmp;
      }
      return a - b;
    });
    return { dataset: await rebuild(ds, { rows: order }) };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (cols, p) => [
    `df = df.sort_values(${pyList(cols)}, ascending=${JSON.stringify(cols.map((c) => !(p.descending as string[]).includes(c))).replace(/true/g, "True").replace(/false/g, "False")}, kind="stable", na_position=${py((p.naPosition as string | undefined) ?? "last")})`,
    "is_train = is_train.loc[df.index]",
  ],
};

const dropDuplicates: OperationSpec = {
  id: "drop_duplicates",
  version: 1,
  family: "structure",
  label: "Drop duplicate rows",
  doc: { summary: "Remove rows that repeat the values of the selected columns, keeping the first, the last, or none of them.", reference: "pandas.DataFrame.drop_duplicates(subset, keep)" },
  params: [{ name: "keep", type: "enum", default: "first", choices: ["first", "last", "none"], basic: true }],
  columns: { min: 1 },
  kind: "stateless",
  trainingOnly: true,
  async apply(ds, cols, p, _s, ctx) {
    const s = cols.map(stringsOf);
    const key = (i: number) => cols.map((c, k) => (c.valid[i] ? `v${s[k]![i]}` : "\u0000")).join("\u0001");
    // Training rows only: validation / test rows stand for new data, where this step is skipped (they are
    // kept, and do not decide which training row of a group survives).
    const fit = new Set(ctx.fitRows);
    const groups = new Map<string, number[]>();
    ds.rowIds.forEach((_, i) => {
      if (!fit.has(i)) return;
      const k = key(i);
      const g = groups.get(k) ?? [];
      g.push(i);
      groups.set(k, g);
    });
    const keep = new Set<number>();
    for (const g of groups.values()) {
      if (p.keep === "first") keep.add(g[0]!);
      else if (p.keep === "last") keep.add(g[g.length - 1]!);
      else if (g.length === 1) keep.add(g[0]!);
    }
    const rows = ds.rowIds.map((_, i) => i).filter((i) => keep.has(i) || !fit.has(i));
    return { dataset: await rebuild(ds, { rows }), diagnostics: { removed: ds.rowIds.length - rows.length } };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (cols, p) => [
    `_dup = df[is_train].duplicated(subset=${pyList(cols)}, keep=${p.keep === "none" ? "False" : py(p.keep as string)})  # training rows only`,
    "df = df.drop(index=_dup[_dup].index)",
    "is_train = is_train.loc[df.index]",
  ],
};

const sampleRows: OperationSpec = {
  id: "sample_rows",
  version: 1,
  family: "structure",
  label: "Sample rows",
  doc: {
    summary: "Random sample of rows (a count or a fraction), with or without replacement, reproducible from the seed.",
    notes: "Training-only. With replacement, repeated rows get ids like r…#2.",
    reference: "pandas.DataFrame.sample(n | frac, replace, random_state)",
  },
  params: [
    { name: "mode", type: "enum", default: "fraction", choices: ["fraction", "count"], basic: true },
    { name: "fraction", type: "number", default: FACTORY_SAMPLE.fraction, min: 0, exclusiveMin: true, dependsOn: { name: "mode", values: ["fraction"] }, basic: true },
    { name: "count", type: "int", default: 100, min: 1, dependsOn: { name: "mode", values: ["count"] }, basic: true },
    { name: "replace", type: "bool", default: false },
    { name: "seed", type: "seed", default: "0" },
    { name: "weights", type: "column", default: null, nullable: true, doc: "Numeric column of sampling weights (missing = 0; negative refused)." },
    { name: "stratifyBy", type: "column", default: null, nullable: true, doc: "Sample within each group of this column: the count, or the fraction, applies to every group." },
  ],
  columns: null,
  kind: "stateless",
  trainingOnly: true,
  async apply(ds, _c, p, _s, ctx) {
    // Training rows only: the sample is drawn from the training rows; validation / test rows stand for new
    // data, where this step is skipped, and are kept as they are (after the sampled rows when drawing
    // with replacement, in place otherwise). Without a split every row is a training row.
    const pool = [...ctx.fitRows].sort((a, b) => a - b);
    const fit = new Set(pool);
    const others = ds.rowIds.map((_, i) => i).filter((i) => !fit.has(i));
    if (p.weights || p.stratifyBy) return { dataset: await sampleGrouped(ds, pool, others, p, ctx.exports) };
    const n = pool.length;
    const k = p.mode === "count" ? (p.count as number) : Math.round((p.fraction as number) * n);
    if (!p.replace && k > n) throw new Error(`Cannot sample ${k} of ${n} training rows without replacement.`);
    let rows: number[];
    if (p.replace) {
      // Draws with replacement from the bootstrap stream: ceil(k / n) resamples, truncated to k.
      rows = [];
      for (const idx of bootstrapIndexBatches(ctx.exports, n, Math.ceil(k / n), seedOf(p.seed))) for (const i of idx) rows.push(pool[i]!);
      rows = [...rows.slice(0, k), ...others];
    } else {
      rows = [...fisherYatesIndices(ctx.exports, n, seedOf(p.seed), "sample").slice(0, k).map((i) => pool[i]!), ...others].sort((a, b) => a - b);
    }
    let out = await rebuild(ds, { rows });
    if (p.replace) {
      const seen = new Map<string, number>();
      const ids = out.rowIds.map((id) => {
        const c = (seen.get(id) ?? 0) + 1;
        seen.set(id, c);
        return c === 1 ? id : `${id}#${c}`;
      });
      out = await (await import("../../dataset/canonical")).createDataset({
        id: out.id,
        columns: out.columns,
        rowCount: ids.length,
        parentFingerprint: ds.fingerprint,
        version: out.version,
        rowIds: ids,
        ...(out.rowProvenance ? { rowProvenance: out.rowProvenance } : {}),
      });
    }
    return { dataset: out };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (_c, p) => [
    `_s = df[is_train]${p.stratifyBy ? `.groupby(${py(String(p.stratifyBy))}, dropna=False)` : ""}.sample(${p.mode === "count" ? `n=${p.count}` : `frac=${p.fraction}`}, replace=${p.replace ? "True" : "False"}${p.weights ? `, weights=df[is_train][${py(String(p.weights))}].fillna(0)` : ""}, random_state=${p.seed})  # training rows only`,
    "df = pd.concat([_s, df[~is_train]])",
    "is_train = pd.Series([True] * len(_s) + [False] * int((~is_train).sum()), index=df.index)",
  ],
};

/** Repeated rows get ids r…#2, r…#3 (sampling with replacement). */
async function withRepeatIds(ds: import("../../dataset/types").CanonicalDataset, out: import("../../dataset/types").CanonicalDataset) {
  const seen = new Map<string, number>();
  const ids = out.rowIds.map((id) => {
    const c = (seen.get(id) ?? 0) + 1;
    seen.set(id, c);
    return c === 1 ? id : `${id}#${c}`;
  });
  return (await import("../../dataset/canonical")).createDataset({ id: out.id, columns: out.columns, rowCount: ids.length, parentFingerprint: ds.fingerprint, version: out.version, rowIds: ids, ...(out.rowProvenance ? { rowProvenance: out.rowProvenance } : {}) });
}

/**
 * Weighted and / or stratified sampling of the training rows (pandas sample(weights) /
 * groupby().sample()). Without replacement, weighted draws use Efraimidis–Spirakis keys u^(1 / w);
 * with replacement, inverse-CDF draws. Uniform numbers come from the engine's "sample" stream.
 */
async function sampleGrouped(ds: import("../../dataset/types").CanonicalDataset, pool: number[], others: number[], p: Record<string, unknown>, ex: import("../../engine/types").EngineExports) {
  const find = (name: unknown) => {
    const c = ds.columns.find((x) => x.meta.id === name || x.meta.name === name);
    if (!c) throw new Error(`Column "${String(name)}" not found.`);
    return c;
  };
  let w: number[] | null = null;
  if (p.weights) {
    const wc = find(p.weights);
    const nv = numericOf(wc);
    w = ds.rowIds.map((_, i) => (nv.valid[i] ? nv.values[i]! : 0));
    if (w.some((x) => x < 0 || !Number.isFinite(x))) throw new Error("Weights must be finite and not negative.");
  }
  const strata = new Map<string, number[]>();
  if (p.stratifyBy) {
    const g = find(p.stratifyBy);
    const keys = stringsOf(g);
    for (const i of pool) {
      const k = g.valid[i] ? `v${keys[i]}` : "\u0000";
      strata.set(k, [...(strata.get(k) ?? []), i]);
    }
  } else strata.set("all", pool);
  const { seedPrng, selectStream, nextF64 } = await import("../../engine/api");
  seedPrng(ex, seedOf(p.seed));
  selectStream(ex, "sample");
  const rows: number[] = [];
  for (const group of strata.values()) {
    const n = group.length;
    const k = p.mode === "count" ? (p.count as number) : Math.round((p.fraction as number) * n);
    const wt = group.map((i) => (w ? w[i]! : 1));
    const positive = wt.filter((x) => x > 0).length;
    if (!p.replace && k > n) throw new Error(`Cannot sample ${k} of ${n} rows of a group without replacement.`);
    if (!p.replace && k > positive) throw new Error(`Cannot sample ${k} rows: only ${positive} have a weight above 0.`);
    if (p.replace && k > 0 && positive === 0) throw new Error("Every weight of a group is 0.");
    if (p.replace) {
      const total = wt.reduce((a, b) => a + b, 0);
      const cum: number[] = [];
      let acc = 0;
      for (const x of wt) cum.push((acc += x));
      for (let d = 0; d < k; d++) {
        const u = nextF64(ex) * total;
        let lo = 0;
        while (lo < cum.length - 1 && (cum[lo]! <= u || wt[lo] === 0)) lo++;
        rows.push(group[lo]!);
      }
    } else {
      const keys = group.map((_, j) => ({ j, key: wt[j]! > 0 ? Math.log(nextF64(ex) || Number.MIN_VALUE) / wt[j]! : -Infinity }));
      keys.sort((a, b) => b.key - a.key || a.j - b.j);
      for (const x of keys.slice(0, k)) rows.push(group[x.j]!);
    }
  }
  if (!p.replace) rows.sort((a, b) => a - b);
  const out = await rebuild(ds, { rows: [...rows, ...others].sort((a, b) => (p.replace ? 0 : a - b)) });
  return p.replace ? withRepeatIds(ds, out) : out;
}

const addRowIndex: OperationSpec = {
  id: "add_row_index",
  version: 1,
  family: "structure",
  label: "Add a row number",
  doc: { summary: "New integer column with the current row position (0- or 1-based)." },
  params: [
    { name: "name", type: "string", default: "row_number", basic: true },
    { name: "start", type: "int", default: 0, min: 0, max: 1 },
  ],
  columns: null,
  kind: "stateless",
  async apply(ds, _c, p) {
    const name = uniqueName(p.name as string, ds.columns.map((c) => c.meta.name));
    const col = newColumn("row_index", name, "Integer", ds.rowIds.map((_, i) => BigInt(i + (p.start as number))), ds.rowIds.map(() => true));
    return { dataset: await rebuild(ds, { insertAfter: new Map([["", [col]]]) }), roles: { row_index: "id" } };
  },
  schemaEffect: (schema, _c, p) => ({
    schema: { ...schema, columns: [...schema.columns, { id: "row_index", name: uniqueName(p.name as string, schema.columns.map((c) => c.name)), type: "Integer", missingPct: 0 }] },
    roles: { row_index: "id" },
  }),
  codegen: (_c, p) => [`df[${py(p.name as string)}] = np.arange(len(df)) + ${p.start}`],
};

const expression: OperationSpec = {
  id: "expression",
  version: 1,
  family: "math",
  label: "New column from a formula",
  doc: { summary: "Compute a numeric column from an allow-listed formula over [column] references (evaluated in Wasm; a result that is not a finite number becomes missing): arithmetic, comparisons, and / or / not, if(cond, a, b) or cond ? a : b, mod / %, floor, ceil, trunc, sign, round(x, decimals), atan2, hypot, rowmean / rowsum / rowstd / rowmin / rowmax / rowcount(…), ismissing([col]), and [text column] == \"value\".", notes: "Referencing the target in a feature is flagged by the leakage check." },
  params: [
    { name: "formula", type: "string", default: "", basic: true },
    { name: "name", type: "string", default: "new_feature", basic: true },
  ],
  columns: null,
  kind: "stateless",
  async apply(ds, _c, p, _s, ctx) {
    const name = (p.name as string).trim();
    if (!name) throw new Error("Output column name is required.");
    if (ds.columns.some((c) => c.meta.name === name)) throw new Error(`A column is already named "${name}".`);
    const { parsed, columns, columnMetas } = prepareExpression(p.formula as string, ds);
    const r = evaluateExpression(ctx.exports, parsed, columns, { nRows: ds.rowIds.length });
    const id = `expr:${name}`;
    // A result that is not a finite number (x / 0, 0 / 0, overflow) becomes missing, as in "Math operations":
    // a Float column holds no NaN, and ±Infinity would poison every later statistic.
    const values = Array.from(r.values);
    const col = newColumn(id, name, "Float", values, Array.from(r.valid).map((ok, i) => ok && Number.isFinite(values[i]!)));
    return { dataset: await rebuild(ds, { insertAfter: new Map([["", [col]]]) }), derivedFrom: { [id]: columnMetas.map((c) => c.meta.id) } };
  },
  schemaEffect(schema: DatasetSchema, _c, p) {
    const name = (p.name as string).trim();
    const refs = [...(p.formula as string).matchAll(/\[([^\]]+)\]/g)].map((m) => m[1]!);
    const missing = refs.filter((r) => !schema.columns.some((c) => c.name === r));
    const errors = [
      ...(!name ? ["Output column name is required."] : []),
      ...(schema.columns.some((c) => c.name === name) ? [`A column is already named "${name}".`] : []),
      ...missing.map((r) => `Formula references [${r}], not available at this step.`),
    ];
    return { schema: { ...schema, columns: [...schema.columns, { id: `expr:${name}`, name, type: "Float" }] }, errors };
  },
  codegen: (_c, p) => [`# formula: ${p.formula}`, `df[${py(p.name as string)}] = df.eval(${py((p.formula as string).replace(/\[([^\]]+)\]/g, "`$1`"))})  # check function names (log, sqrt…) map to numpy`],
};

const filterRows: OperationSpec = {
  id: "filter_rows",
  version: 1,
  family: "structure",
  label: "Filter rows by a condition",
  doc: {
    summary: "Keep the rows where a formula is true (non-zero), e.g. [age] >= 18 and [country] == \"FR\". Rows where the condition is missing are dropped by default.",
    notes: "Applies to every partition alike (it learns nothing). A condition on the target column gets a warning: test rows would be selected using their own outcome.",
  },
  params: [
    { name: "formula", type: "string", default: "", basic: true },
    { name: "missing", type: "enum", default: "drop", choices: ["drop", "keep"], doc: "Rows whose condition is missing." },
  ],
  columns: null,
  kind: "stateless",
  async apply(ds, _c, p, _s, ctx) {
    const { parsed, columns, columnMetas } = prepareExpression(p.formula as string, ds);
    const r = evaluateExpression(ctx.exports, parsed, columns, { nRows: ds.rowIds.length });
    const onTarget = columnMetas.filter((c) => ctx.roles[c.meta.id] === "target").map((c) => c.meta.name);
    const rows: number[] = [];
    let missing = 0;
    for (let i = 0; i < ds.rowIds.length; i++) {
      if (!r.valid[i]) {
        missing++;
        if (p.missing === "keep") rows.push(i);
      } else if (r.values[i] !== 0 && !Number.isNaN(r.values[i])) rows.push(i);
    }
    const warnings = missing ? [`${missing} row(s) have a missing condition (${p.missing === "keep" ? "kept" : "dropped"}).`] : [];
    if (onTarget.length) warnings.push(`The condition uses the target (${[...new Set(onTarget)].join(", ")}): rows are selected by their outcome, which biases evaluation when test rows are filtered too.`);
    return { dataset: await rebuild(ds, { rows }), warnings, diagnostics: { kept: rows.length, removed: ds.rowIds.length - rows.length, missingCondition: missing } };
  },
  schemaEffect(schema: DatasetSchema, _c, p) {
    const refs = [...(p.formula as string).matchAll(/\[([^\]]+)\]/g)].map((m) => m[1]!);
    const missing = refs.filter((r) => !schema.columns.some((c) => c.name === r));
    return { schema, errors: [...(!(p.formula as string).trim() ? ["The condition is empty."] : []), ...missing.map((r) => `Condition references [${r}], not available at this step.`)] };
  },
  codegen: (_c, p) => [`df = df[df.eval(${py((p.formula as string).replace(/\[([^\]]+)\]/g, "`$1`"))}).fillna(${p.missing === "keep" ? "True" : "False"}).astype(bool)]`],
};

export const structureOps: OperationSpec[] = [keepColumns, dropColumns, dropColumnByIndex, renameColumn, cast, sortRowsOp, dropDuplicates, sampleRows, addRowIndex, expression, filterRows];
