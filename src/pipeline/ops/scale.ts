/** Scaling operations (Audit 01 SCALE-*), fitted on training rows. */
import * as pre from "../../engine/preprocess-api";
import { quantileType7 } from "../../engine/api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { columnwise } from "./columnwise";
import { floatColumn, numericOf, pyList, rebuild, schemaReplaceType, sortedValid } from "./util";
import type { ColumnData } from "../../dataset/types";

const fitLine = (cls: string, args: string, cols: string[]) => [
  `from sklearn.preprocessing import ${cls}`,
  `_cols = ${pyList(cols)}`,
  `_t = ${cls}(${args}).fit(df.loc[is_train, _cols])`,
  "df[_cols] = _t.transform(df[_cols])",
];

export const scaleOps: OperationSpec[] = [
  columnwise<[number, number]>({
    id: "scale_standard",
    label: "Standardize (z-score)",
    family: "scale",
    doc: {
      summary: "Subtract the mean and divide by the standard deviation learned on training rows.",
      formula: "z = (x − μ) / σ, σ population std (ddof = 0); σ = 0 → 1",
      reference: "sklearn.preprocessing.StandardScaler",
    },
    params: [
      { name: "withMean", type: "bool", default: true, basic: true, doc: "Subtract the mean." },
      { name: "withStd", type: "bool", default: true, basic: true, doc: "Divide by the standard deviation." },
    ],
    fit: (ex, v, ok) => {
      const f = pre.fitStandard(ex, v, ok);
      return [f.params[0]!, f.params[1]!];
    },
    apply: (ex, v, ok, p, s) =>
      pre.transformCenterScale(ex, v, ok, p.withMean ? s![0] : 0, p.withStd ? s![1] : 1),
    codegen: (cols, p) => fitLine("StandardScaler", `with_mean=${p.withMean ? "True" : "False"}, with_std=${p.withStd ? "True" : "False"}`, cols),
  }),
  columnwise<[number, number]>({
    id: "scale_minmax",
    label: "Min-max scale",
    family: "scale",
    doc: {
      summary: "Map the training range [min, max] onto [low, high].",
      formula: "x' = low + (x − min)(high − low) / (max − min); constant column → low",
      reference: "sklearn.preprocessing.MinMaxScaler",
    },
    params: [
      { name: "low", type: "number", default: 0, basic: true },
      { name: "high", type: "number", default: 1, basic: true },
      { name: "clip", type: "bool", default: false, doc: "Clip new values outside the training range." },
    ],
    fit: (ex, v, ok) => {
      const f = pre.fitMinMax(ex, v, ok);
      return [f.params[0]!, f.params[1]!];
    },
    apply: (ex, v, ok, p, s) => {
      const low = p.low as number;
      const high = p.high as number;
      if (!(high > low)) throw new Error("Min-max scale: high must be greater than low.");
      const r = pre.transformMinMax(ex, v, ok, s![0], s![1], low, high);
      return p.clip ? pre.transformClip(ex, r.values, r.valid, low, high) : r;
    },
    codegen: (cols, p) => fitLine("MinMaxScaler", `feature_range=(${p.low}, ${p.high}), clip=${p.clip ? "True" : "False"}`, cols),
  }),
  columnwise<number>({
    id: "scale_maxabs",
    label: "Max-abs scale",
    family: "scale",
    doc: { summary: "Divide by the largest absolute training value (keeps zeros and signs).", formula: "x' = x / max|x|; 0 → 1", reference: "sklearn.preprocessing.MaxAbsScaler" },
    params: [],
    fit: (ex, v, ok) => pre.fitMaxAbs(ex, v, ok).params[0]!,
    apply: (ex, v, ok, _p, s) => pre.transformCenterScale(ex, v, ok, 0, s!),
    codegen: (cols) => fitLine("MaxAbsScaler", "", cols),
  }),
  columnwise<[number, number]>({
    id: "scale_robust",
    label: "Robust scale",
    family: "scale",
    doc: {
      summary: "Subtract the median and divide by an inter-quantile range (robust to outliers).",
      formula: "x' = (x − median) / (q_high − q_low); range 0 → 1 (type-7 quantiles)",
      reference: "sklearn.preprocessing.RobustScaler",
    },
    params: [
      { name: "withCentering", type: "bool", default: true, basic: true },
      { name: "withScaling", type: "bool", default: true, basic: true },
      { name: "quantileLow", type: "number", default: 25, min: 0, max: 100 },
      { name: "quantileHigh", type: "number", default: 75, min: 0, max: 100 },
    ],
    fit: (ex, v, ok, p) => {
      const sorted = sortedValid(ex, v, ok);
      if (!sorted.length) return [0, 1];
      const lo = p.quantileLow as number;
      const hi = p.quantileHigh as number;
      if (!(hi > lo)) throw new Error("Robust scale: quantileHigh must exceed quantileLow.");
      const med = quantileType7(ex, sorted, 0.5);
      const range = quantileType7(ex, sorted, hi / 100) - quantileType7(ex, sorted, lo / 100);
      return [med, range];
    },
    apply: (ex, v, ok, p, s) =>
      pre.transformCenterScale(ex, v, ok, p.withCentering ? s![0] : 0, p.withScaling ? s![1] : 1),
    codegen: (cols, p) =>
      fitLine(
        "RobustScaler",
        `with_centering=${p.withCentering ? "True" : "False"}, with_scaling=${p.withScaling ? "True" : "False"}, quantile_range=(${p.quantileLow}, ${p.quantileHigh})`,
        cols,
      ),
  }),
  columnwise<number | { exp: number }>({
    id: "scale_decimal",
    label: "Decimal scaling",
    family: "scale",
    doc: { summary: "Divide by the smallest power of ten above the largest |x|.", formula: "x' = x / 10^j, j smallest with max|x| / 10^j < 1" },
    params: [],
    // State: { exp: j }. A plain number is a divisor saved by an earlier version (still applied as is).
    fit: (ex, v, ok) => ({ exp: pre.fitDecimalScale(ex, v, ok).params[0]! }),
    apply: (ex, v, ok, _p, s) => (typeof s === "number" ? pre.transformDivide(ex, v, ok, s) : pre.transformDivPow10(ex, v, ok, s!.exp)),
    codegen: (cols) => [`_cols = ${pyList(cols)}`, "_d = 10.0 ** np.floor(np.log10(df.loc[is_train, _cols].abs().max()) + 1)", "df[_cols] = df[_cols] / _d"],
  }),
  columnwise<[number, number]>({
    id: "scale_pareto",
    label: "Pareto scaling",
    family: "scale",
    doc: { summary: "Centre and divide by the square root of the standard deviation (metabolomics).", formula: "x' = (x − μ) / √σ" },
    params: [],
    fit: (ex, v, ok) => {
      const f = pre.fitPareto(ex, v, ok);
      return [f.params[0]!, f.params[1]!];
    },
    apply: (ex, v, ok, _p, s) => pre.transformCenterScale(ex, v, ok, s![0], s![1]),
  }),
  {
    id: "normalize_rows",
    version: 1,
    family: "scale",
    label: "Normalize rows",
    doc: {
      summary: "Scale each row of the selected columns to unit norm (L1, L2 or max).",
      formula: "x_ij' = x_ij / ‖x_i‖; zero rows unchanged",
      reference: "sklearn.preprocessing.Normalizer",
    },
    params: [{ name: "norm", type: "enum", default: "l2", choices: ["l1", "l2", "max"], basic: true }],
    columns: { min: 2, types: NUMERIC_TYPES },
    kind: "stateless",
    async apply(ds, cols, p, _s, ctx) {
      const rows = ds.rowIds.length;
      const k = cols.length;
      const num = cols.map(numericOf);
      const m: number[] = new Array(rows * k);
      const ok: boolean[] = new Array(rows * k);
      for (let i = 0; i < rows; i++) for (let j = 0; j < k; j++) {
        m[i * k + j] = num[j]!.values[i]!;
        ok[i * k + j] = num[j]!.valid[i]!;
      }
      const r = pre.transformRowNorm(ctx.exports, m, ok, rows, k, p.norm as "l1" | "l2" | "max");
      const replace = new Map<string, ColumnData>();
      cols.forEach((c, j) => {
        replace.set(c.meta.id, floatColumn(c.meta, Array.from({ length: rows }, (_, i) => r.values[i * k + j]!), Array.from({ length: rows }, (_, i) => r.valid[i * k + j]!)));
      });
      return { dataset: await rebuild(ds, { replace }) };
    },
    schemaEffect: (schema, cols) => ({ schema: schemaReplaceType(schema, cols.map((c) => c.id), "Float") }),
    codegen: (cols, p) => [
      "from sklearn.preprocessing import Normalizer",
      `_cols = ${pyList(cols)}`,
      `df[_cols] = Normalizer(norm=${JSON.stringify(p.norm)}).fit_transform(df[_cols])`,
    ],
  },
];

