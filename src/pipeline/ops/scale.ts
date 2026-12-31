/** Scaling operations, fitted on training rows. */
import * as pre from "../../engine/preprocess-api";
import { quantileType7 } from "../../engine/api";
import type { OperationSpec } from "../spec";
import { columnwise } from "./columnwise";
import { sortedValid } from "./util";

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
      { name: "clip", type: "bool", default: false, doc: "New values outside the range seen in training are brought back to its limits." },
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
  }),
];

