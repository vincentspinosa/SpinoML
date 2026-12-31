/** The charts of one dataset that need no trend, and the metrics of a model: histogram, bars of categories and of missing values, hexagons, correlations. */
import type { BasicChart } from "../types";
import { toEchartsOption } from "../echarts-options";
import {
  computeCategoricalBars,
  computeCorrelationHeatmap,
  computeHexbin,
  computeHistogram,
  computeMissingBars,
} from "../compute";
import { computeMetricBars } from "../run-charts";
import { registerChart, type ChartSpec } from "../registry";

const ONE = { min: 1, max: 1, numeric: true };
const TWO = { min: 2, max: 2, numeric: true };
const to = (d: BasicChart) => toEchartsOption(d);

const specs: ChartSpec<BasicChart>[] = [
  {
    kind: "histogram",
    label: "Histogram",
    purpose: "data",
    doc: "Counts in equal-width bins (Freedman–Diaconis by default); bars span their bin edges.",
    inputs: { columns: ONE, needs: ["dataset"] },
    options: [{ name: "binCount", type: "int", default: null, nullable: true, min: 1, doc: "The number of bars. null: chosen from the data (Freedman–Diaconis rule)." }],
    compute: (ctx, r) => computeHistogram(ctx.exports, ctx.dataset!, r.columns[0]!, r.options.binCount != null ? { binCount: r.options.binCount as number } : {}),
    toEcharts: to,
  },
  { kind: "missing_bars", label: "Missing values by column", purpose: "data", doc: "Count of missing cells per column.", inputs: { needs: ["dataset"] }, options: [], compute: (ctx) => computeMissingBars(ctx.dataset!), toEcharts: to },
  {
    kind: "categorical_bars",
    label: "Category counts",
    purpose: "data",
    doc: "Most frequent categories, the rest summed as other.",
    inputs: { columns: { min: 1, max: 1, numeric: false }, needs: ["dataset"] },
    options: [{ name: "topN", type: "int", default: 20, min: 1 }],
    compute: (ctx, r) => computeCategoricalBars(ctx.dataset!, r.columns[0]!, { topN: r.options.topN as number }),
    toEcharts: to,
  },
  {
    kind: "hexbin",
    label: "Hexagonal binning",
    purpose: "data",
    doc: "Counts in hexagons tiling the plane (axes normalised to [0, 1]), coloured by count.",
    inputs: { columns: TWO, needs: ["dataset"] },
    options: [{ name: "gridSize", type: "int", default: 20, min: 2, max: 100 }],
    compute: (ctx, r) => computeHexbin(ctx.dataset!, r.columns[0]!, r.columns[1]!, { gridSize: r.options.gridSize as number }),
    toEcharts: to,
  },
  { kind: "metric_bars", label: "Metrics (train vs test)", purpose: "model", doc: "One line per metric, one bar per part (train, test): each bar starts at 0, and its value is written at its end.", inputs: { needs: ["dataset", "run"] }, options: [], compute: (ctx) => computeMetricBars(ctx.dataset!, ctx.run!), toEcharts: to },
  {
    kind: "correlation_heatmap",
    label: "Correlation matrix",
    purpose: "data",
    doc: "Pairwise-complete correlations on a symmetric, colour-blind-safe diverging scale.",
    inputs: { columns: { min: 0, max: 200, numeric: true }, needs: ["dataset"] },
    options: [{ name: "method", type: "enum", default: "pearson", choices: ["pearson", "spearman", "kendall"] }],
    compute: (ctx, r) => computeCorrelationHeatmap(ctx.exports, ctx.dataset!, { method: r.options.method as "pearson", ...(r.columns.length ? { columns: r.columns } : {}) }),
    toEcharts: to,
  },
];

for (const s of specs) registerChart(s);
