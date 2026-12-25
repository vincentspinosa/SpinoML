/** Value transforms (Audit 01 TRANS-*). Numerics in Wasm. */
import type { ColumnData } from "../../dataset/types";
import * as pre from "../../engine/preprocess-api";
import type { ParamValues } from "../../core/params";
import * as tr from "../../engine/transforms-api";
import * as p2 from "../../engine/prep2-api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import type { ColumnSchema, DatasetSchema } from "../schema";
import { columnwise } from "./columnwise";
import { derivedId, floatColumn, gather, newColumn, numericOf, py, pyList, rebuild, schemaInsertAfter, schemaRemove, schemaReplaceType, uniqueName } from "./util";


interface PowerState {
  lambda: number;
  mean: number;
  std: number;
}

function powerOp(kind: "box_cox" | "yeo_johnson") {
  const isBC = kind === "box_cox";
  return columnwise<PowerState>({
    id: kind,
    label: isBC ? "Box-Cox transform" : "Yeo-Johnson transform",
    family: "transform",
    doc: {
      summary: `Power transform towards normality; λ by maximum likelihood on training rows (or fixed), optionally standardized.${isBC ? " Requires x > 0." : ""}`,
      formula: isBC ? "y = (x^λ − 1)/λ, λ ≠ 0; ln x, λ = 0" : "Yeo-Johnson (2000) piecewise power, defined for all real x",
      reference: `sklearn.preprocessing.PowerTransformer(method="${isBC ? "box-cox" : "yeo-johnson"}")`,
    },
    params: [
      { name: "lambda", type: "number", default: null, nullable: true, doc: "Empty = maximum likelihood on training rows." },
      { name: "standardize", type: "bool", default: true, basic: true, doc: "Zero mean, unit variance after the transform (sklearn default)." },
    ],
    fit: (ex, v, ok, p) => {
      if (isBC && p.lambda === null) {
        const seen = new Set(v.filter((_, i) => ok[i]));
        if (seen.size === 1) throw new Error("λ cannot be estimated from a constant column (as scipy.stats.boxcox): give λ.");
      }
      const lambda = (p.lambda as number | null) ?? (isBC ? tr.fitBoxCoxLambda(ex, v, ok) : tr.fitYeoJohnsonLambda(ex, v, ok));
      const t = isBC ? tr.transformBoxCox(ex, v, ok, lambda) : tr.transformYeoJohnson(ex, v, ok, lambda);
      const s = pre.fitStandard(ex, t.values, t.valid);
      return { lambda, mean: s.params[0]!, std: s.params[1]! };
    },
    apply: (ex, v, ok, p, s) => {
      const t = isBC ? tr.transformBoxCox(ex, v, ok, s!.lambda) : tr.transformYeoJohnson(ex, v, ok, s!.lambda);
      return p.standardize ? pre.transformCenterScale(ex, t.values, t.valid, s!.mean, s!.std) : t;
    },
    codegen: (cols, p) => [
      "from sklearn.preprocessing import PowerTransformer",
      `_cols = ${pyList(cols)}`,
      `_t = PowerTransformer(method=${py(isBC ? "box-cox" : "yeo-johnson")}, standardize=${p.standardize ? "True" : "False"}).fit(df.loc[is_train, _cols])`,
      ...(p.lambda !== null ? [`_t.lambdas_[:] = ${p.lambda}  # fixed λ`] : []),
      "df[_cols] = _t.transform(df[_cols])",
    ],
  });
}

const binning: OperationSpec = {
  id: "binning",
  version: 1,
  family: "transform",
  label: "Bin values",
  doc: {
    summary: "Discretize into bins: equal width, equal frequency (quantile) or explicit edges, learned on training rows. Output the bin number or one 0/1 column per bin.",
    formula: "Duplicate quantile edges are removed (fewer bins, reported); a constant column → one bin.",
    reference: "sklearn.preprocessing.KBinsDiscretizer",
  },
  params: [
    { name: "strategy", type: "enum", default: "quantile", choices: ["uniform", "quantile", "explicit"], basic: true },
    { name: "nBins", type: "int", default: tr.FACTORY_TRANSFORM.nBins, min: 2, max: 1000, dependsOn: { name: "strategy", values: ["uniform", "quantile"] }, basic: true },
    { name: "edges", type: "list", items: "number", default: [], dependsOn: { name: "strategy", values: ["explicit"] }, doc: "Increasing edges; outer bins are open-ended." },
    { name: "output", type: "enum", default: "ordinal", choices: ["ordinal", "onehot"], basic: true },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    return cols.map((c) => {
      if (p.strategy === "explicit") {
        const e = p.edges as number[];
        if (e.length < 2 || e.some((x, i) => i > 0 && !(x > e[i - 1]!))) throw new Error("Explicit edges must be at least two increasing numbers.");
        return [-Infinity, ...e.slice(1, -1), Infinity];
      }
      const { values, valid } = numericOf(c);
      return tr.fitBinEdges(ctx.exports, gather(values, ctx.fitRows), gather(valid, ctx.fitRows), {
        nBins: p.nBins as number,
        strategy: p.strategy as "uniform" | "quantile",
      });
    });
  },
  async apply(ds, cols, p, state, ctx) {
    const edges = state as number[][];
    const replace = new Map<string, ColumnData>();
    const insertAfter = new Map<string, ColumnData[]>();
    const remove = new Set<string>();
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const warnings: string[] = [];
    cols.forEach((c, k) => {
      const e = edges[k]!;
      const nb = e.length - 1;
      if (p.strategy !== "explicit" && nb < (p.nBins as number)) warnings.push(`"${c.meta.name}": ${nb} bin(s) instead of ${p.nBins} (tied values).`);
      const { values, valid } = numericOf(c);
      const b = tr.transformBin(ctx.exports, values, valid, e);
      if (p.output === "ordinal") {
        replace.set(c.meta.id, floatColumn(c.meta, b.values, b.valid));
      } else {
        remove.add(c.meta.id);
        const extra: ColumnData[] = [];
        for (let j = 0; j < nb; j++) {
          const name = uniqueName(`${c.meta.name}_bin${j}`, taken);
          taken.add(name);
          extra.push(newColumn(derivedId(c.meta.id, `bin${j}`), name, "Float", b.values.map((v) => (v === j ? 1 : 0)), b.valid));
        }
        insertAfter.set(c.meta.id, extra);
      }
    });
    return { dataset: await rebuild(ds, { replace, insertAfter, remove }), warnings, diagnostics: { edges: Object.fromEntries(cols.map((c, k) => [c.meta.name, edges[k]])) } };
  },
  schemaEffect(schema, cols, p) {
    if (p.output === "ordinal") return { schema: schemaReplaceType(schema, cols.map((c) => c.id), "Float") };
    const taken = new Set(schema.columns.map((c) => c.name));
    let next: DatasetSchema = schema;
    const nb = p.strategy === "explicit" ? Math.max(0, (p.edges as number[]).length - 1) : (p.nBins as number);
    for (const c of cols) {
      const extra: ColumnSchema[] = [];
      for (let j = 0; j < nb; j++) {
        const name = uniqueName(`${c.name}_bin${j}`, taken);
        taken.add(name);
        extra.push({ id: derivedId(c.id, `bin${j}`), name, type: "Float" });
      }
      next = schemaInsertAfter(next, c.id, extra);
    }
    return {
      schema: schemaRemove(next, cols.map((c) => c.id)),
      warnings: p.strategy === "quantile" ? ["Quantile bins can merge on tied values: fewer one-hot columns may appear."] : [],
    };
  },
  codegen: (cols, p) => [
    "from sklearn.preprocessing import KBinsDiscretizer",
    `_cols = ${pyList(cols)}`,
    p.strategy === "explicit"
      ? `for _c in _cols: df[_c] = np.digitize(df[_c], ${JSON.stringify((p.edges as number[]).slice(1, -1))})`
      : `_t = KBinsDiscretizer(n_bins=${p.nBins}, strategy=${py(p.strategy as string)}, encode=${py(p.output === "ordinal" ? "ordinal" : "onehot-dense")}, subsample=None).fit(df.loc[is_train, _cols])`,
    ...(p.strategy === "explicit" ? [] : [p.output === "ordinal" ? "df[_cols] = _t.transform(df[_cols])" : "df = pd.concat([df.drop(columns=_cols), pd.DataFrame(_t.transform(df[_cols]), index=df.index, columns=_t.get_feature_names_out())], axis=1)"]),
  ],
};

/** One operation of "Math operations": "+ 2", "-3", "* 1.5", "/ 4", "^ 2", "log", "log2", "log10", "sqrt", "abs". */
export type MathOp = { op: "+" | "-" | "*" | "/" | "^"; k: number } | { op: "log" | "log2" | "log10" | "sqrt" | "abs" };

export function parseMathOp(text: string): MathOp | null {
  const t = String(text).trim().toLowerCase();
  if (["log", "log2", "log10", "sqrt", "abs"].includes(t)) return { op: t as "log" };
  const m = /^([+\-*/^])\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)$/.exec(t);
  if (!m) return null;
  const k = Number(m[2]);
  return Number.isFinite(k) ? { op: m[1] as "+", k } : null;
}

function mathOpsProblems(p: ParamValues): string[] {
  const list = (p.operations as string[] | undefined) ?? [];
  if (!list.length) return ['Add at least one operation, for example "* 2", "+ 1" or "log".'];
  const out: string[] = [];
  list.forEach((s, i) => {
    const o = parseMathOp(s);
    if (!o) out.push(`Operation ${i + 1} ("${s}") is not understood: use + − * / ^ followed by a number, or log, log2, log10, sqrt, abs.`);
    else if (o.op === "/" && o.k === 0) out.push(`Operation ${i + 1} divides by zero.`);
  });
  return out;
}

export const transformOps: OperationSpec[] = [
  columnwise({
    id: "math_ops",
    label: "Math operations",
    family: "transform",
    doc: {
      summary: "Apply a list of operations, in order, to each selected column: add, subtract, multiply, divide or raise to a power by a number, then logarithm, square root or absolute value. A result that is not a number (log of 0 or less, square root of a negative) becomes missing.",
      formula: 'e.g. ["+ 1", "log", "* 100"]: y = 100 · ln(x + 1)',
      reference: "numpy / pandas element-wise arithmetic",
    },
    params: [{ name: "operations", type: "list", items: "string", default: [], basic: true, label: "Operations, in order", doc: '"+ 2", "- 3", "* 1.5", "/ 4", "^ 2", "log", "log2", "log10", "sqrt", "abs" — applied one after the other.' }],
    missing: "may_add",
    check: mathOpsProblems,
    apply: (ex, values, valid, p) => {
      let v = values;
      let ok = valid;
      for (const s of (p.operations as string[]) ?? []) {
        const o = parseMathOp(s);
        if (!o) throw new Error(`Operation "${s}" is not understood.`);
        let r: { values: number[]; valid: boolean[] };
        switch (o.op) {
          case "+":
            r = { values: v.map((x) => x + o.k), valid: ok };
            break;
          case "-":
            r = { values: v.map((x) => x - o.k), valid: ok };
            break;
          case "*":
            r = { values: v.map((x) => x * o.k), valid: ok };
            break;
          case "/":
            // x / 0 is not a number: missing (the shared divide kernel maps a 0 divisor to 1, a scaler rule).
            r = o.k === 0 ? { values: v.map(() => 0), valid: v.map(() => false) } : pre.transformDivide(ex, v, ok, o.k);
            break;
          case "^":
            r = pre.transformPower(ex, v, ok, o.k);
            break;
          case "log":
          case "log2":
          case "log10":
          case "sqrt":
            r = pre.transformUnary(ex, v, ok, o.op);
            break;
          case "abs":
            r = { values: v.map((x) => Math.abs(x)), valid: ok };
            break;
        }
        // Anything that is not a finite number becomes missing.
        v = r.values;
        ok = r.valid.map((b, i) => b && Number.isFinite(v[i]!));
      }
      return { values: v, valid: ok };
    },
    codegen: (cols, p) => [
      `_cols = ${pyList(cols)}`,
      ...((p.operations as string[]) ?? []).map((s) => {
        const o = parseMathOp(s);
        if (!o) return `# not understood: ${s}`;
        switch (o.op) {
          case "+":
          case "-":
          case "*":
          case "/":
            return `df[_cols] = df[_cols] ${o.op} ${o.k}`;
          case "^":
            return `df[_cols] = df[_cols] ** ${o.k}`;
          case "log":
          case "log2":
          case "log10":
            return `df[_cols] = np.${o.op}(df[_cols].where(df[_cols] > 0))`;
          case "sqrt":
            return `df[_cols] = np.sqrt(df[_cols].where(df[_cols] >= 0))`;
          case "abs":
            return "df[_cols] = df[_cols].abs()";
        }
      }),
      "df[_cols] = df[_cols].where(np.isfinite(df[_cols]))",
    ],
  }),
  columnwise({
    id: "log",
    label: "Logarithm",
    family: "transform",
    doc: {
      summary: "Logarithm of x + shift (natural, base 2 or base 10), or log(1 + x). Non-positive arguments become missing.",
      formula: "y = log_b(x + shift); log1p: y = ln(1 + x)",
      reference: "numpy.log / log2 / log10 / log1p",
    },
    params: [
      { name: "base", type: "enum", default: "e", choices: ["e", "2", "10", "log1p"], basic: true },
      { name: "shift", type: "number", default: 0, doc: "Added before the logarithm (ignored for log1p)." },
    ],
    missing: "may_add",
    apply: (ex, v, ok, p) => {
      if (p.base === "log1p") return pre.transformUnary(ex, v, ok, "log1p");
      if (p.base === "2") return pre.transformUnary(ex, v, ok, "log2", p.shift as number);
      return pre.transformUnary(ex, v, ok, p.base === "10" ? "log10" : "log", p.shift as number);
    },
    codegen: (cols, p) => [
      `_cols = ${pyList(cols)}`,
      p.base === "log1p"
        ? "df[_cols] = np.log1p(df[_cols])"
        : `df[_cols] = np.${p.base === "e" ? "log" : p.base === "2" ? "log2" : "log10"}((df[_cols] + ${p.shift}).where(df[_cols] + ${p.shift} > 0))`,
    ],
  }),
  columnwise({
    id: "power",
    label: "Power / square root",
    family: "transform",
    doc: { summary: "Raise x + shift to a fixed exponent (0.5 = square root). Undefined results become missing.", formula: "y = (x + shift)^p" },
    params: [
      { name: "exponent", type: "number", default: 0.5, basic: true },
      { name: "shift", type: "number", default: 0 },
    ],
    missing: "may_add",
    apply: (ex, v, ok, p) => pre.transformPower(ex, v, ok, p.exponent as number, p.shift as number),
    codegen: (cols, p) => [`_cols = ${pyList(cols)}`, `df[_cols] = np.power(df[_cols] + ${p.shift}, ${p.exponent})`],
  }),
  powerOp("box_cox"),
  powerOp("yeo_johnson"),
  columnwise<number[]>({
    id: "quantile_transform",
    label: "Quantile transform",
    family: "transform",
    doc: {
      summary: "Map values through the training quantiles to a uniform or normal distribution (rank-based, robust to outliers).",
      formula: "n_quantiles = min(nQuantiles, training rows); ties averaged; normal output clipped to Φ⁻¹(1e-7 … 1 − 1e-7)",
      reference: "sklearn.preprocessing.QuantileTransformer",
    },
    params: [
      { name: "output", type: "enum", default: "uniform", choices: ["uniform", "normal"], basic: true },
      { name: "nQuantiles", type: "int", default: tr.FACTORY_TRANSFORM.nQuantiles, min: 2 },
    ],
    fit: (ex, v, ok, p) => {
      const n = ok.filter(Boolean).length;
      if (n < 2) throw new Error(n < 1 ? "No training value to learn quantiles from." : "One training value is not enough to learn quantiles: at least 2 are needed.");
      return tr.fitQuantileTransform(ex, v, ok, Math.min(p.nQuantiles as number, n));
    },
    apply: (ex, v, ok, p, s) => tr.transformQuantile(ex, v, ok, s!, p.output as "uniform" | "normal"),
    codegen: (cols, p) => [
      "from sklearn.preprocessing import QuantileTransformer",
      `_cols = ${pyList(cols)}`,
      `_t = QuantileTransformer(n_quantiles=min(${p.nQuantiles}, int(is_train.sum())), output_distribution=${py(p.output as string)}, subsample=None).fit(df.loc[is_train, _cols])`,
      "df[_cols] = _t.transform(df[_cols])",
    ],
  }),
  columnwise({
    id: "rank",
    label: "Rank",
    family: "transform",
    doc: {
      summary: "Replace each value by its rank within the column (1 = smallest). Ties: average, min, max, first (row order) or dense. Optionally as a fraction of the count (pct). Missing values stay missing, or are ranked together first (top) or last (bottom).",
      reference: "pandas.Series.rank(method, pct, na_option)",
      notes: "Computed on the dataset as given (not learned): rank new data together with its batch.",
    },
    params: [
      { name: "method", type: "enum", default: "average", choices: ["average", "min", "max", "first", "dense"], basic: true },
      { name: "pct", type: "bool", default: false },
      { name: "naOption", type: "enum", default: "keep", choices: ["keep", "top", "bottom"], doc: "keep: missing stays missing; top / bottom: missing values are ranked together, before / after the others." },
    ],
    apply: (ex, v, ok, p) => (p.naOption === "top" || p.naOption === "bottom" ? rankWithMissing(v, ok, p.method as string, !!p.pct, p.naOption) : p2.rank(ex, v, ok, p.method as p2.RankMethod, p.pct as boolean)),
    codegen: (cols, p) => [`_cols = ${pyList(cols)}`, `df[_cols] = df[_cols].rank(method=${py(p.method as string)}, pct=${p.pct ? "True" : "False"}, na_option=${py((p.naOption as string | undefined) ?? "keep")})`],
  }),
  binning,
  columnwise({
    id: "binarize",
    label: "Binarize",
    family: "transform",
    doc: { summary: "1 where the value is above a threshold, else 0.", formula: "y = 1[x > threshold]", reference: "sklearn.preprocessing.Binarizer" },
    params: [{ name: "threshold", type: "number", default: 0, basic: true }],
    apply: (ex, v, ok, p) => pre.transformBinarize(ex, v, ok, p.threshold as number),
    codegen: (cols, p) => [`_cols = ${pyList(cols)}`, `df[_cols] = (df[_cols] > ${p.threshold}).astype(float).where(df[_cols].notna())`],
  }),
  columnwise({
    id: "clip",
    label: "Clip to bounds",
    family: "transform",
    doc: { summary: "Limit values to [lower, upper] (empty bound = open).", reference: "pandas.DataFrame.clip" },
    params: [
      { name: "lower", type: "number", default: null, nullable: true, basic: true },
      { name: "upper", type: "number", default: null, nullable: true, basic: true },
    ],
    apply: (ex, v, ok, p) => pre.transformClip(ex, v, ok, (p.lower as number | null) ?? -Infinity, (p.upper as number | null) ?? Infinity),
    codegen: (cols, p) => [`_cols = ${pyList(cols)}`, `df[_cols] = df[_cols].clip(lower=${p.lower ?? "None"}, upper=${p.upper ?? "None"})`],
  }),
  columnwise({
    id: "round",
    label: "Round",
    family: "transform",
    doc: { summary: "Round to a number of decimals, halves away from zero.", formula: "round-half-away-from-zero (not banker's rounding)" },
    params: [{ name: "decimals", type: "int", default: 0, min: -10, max: 15, basic: true }],
    apply: (ex, v, ok, p) => pre.roundHalfAway(ex, v, ok, p.decimals as number),
    codegen: (cols, p) => [`_cols = ${pyList(cols)}`, `df[_cols] = np.sign(df[_cols]) * np.floor(np.abs(df[_cols]) * 10**${p.decimals} + 0.5) / 10**${p.decimals}`],
  }),
];

/** pandas rank with na_option "top" / "bottom": the missing values form one tie group at that end. */
export function rankWithMissing(v: number[], ok: boolean[], method: string, pct: boolean, na: "top" | "bottom"): { values: number[]; valid: boolean[] } {
  const n = v.length;
  const order = v.map((_, i) => i).sort((a, b) => {
    if (ok[a] !== ok[b]) return (ok[a] ? 1 : -1) * (na === "top" ? 1 : -1);
    if (!ok[a]) return a - b;
    return v[a]! < v[b]! ? -1 : v[a]! > v[b]! ? 1 : a - b;
  });
  const same = (a: number, b: number) => (!ok[a] && !ok[b]) || (ok[a] && ok[b] && v[a] === v[b]);
  const rank = new Array<number>(n).fill(0);
  let dense = 0;
  for (let i = 0; i < n; ) {
    let j = i;
    while (j < n && same(order[i]!, order[j]!)) j++;
    dense++;
    for (let k = i; k < j; k++) {
      const r = method === "min" ? i + 1 : method === "max" ? j : method === "first" ? k + 1 : method === "dense" ? dense : (i + 1 + j) / 2;
      rank[order[k]!] = r;
    }
    i = j;
  }
  const denom = method === "dense" ? dense : n;
  return { values: rank.map((r) => (pct ? r / denom : r)), valid: rank.map(() => true) };
}
