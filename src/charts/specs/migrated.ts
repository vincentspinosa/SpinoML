/** The chart kinds of the first Charts page, as registry specs (engines plan 8.1). pair_plot moved to data.ts (diagonal and hue, 8.3). */
import type { InspectionChart } from "../types";
import { toEchartsOption } from "../echarts-options";
import {
  computeBoxPlot,
  computeCategoricalBars,
  computeCorrelationHeatmap,
  computeDendrogram,
  computeEcdf,
  computeHexbin,
  computeHistogram,
  computeMetricBarsFromSession,
  computeMissingBars,
  computeQqNormal,
  computeResidualVsFeatureFromSession,
  computeScatter,
  computeViolin,
} from "../compute";
import { registerChart, type ChartSpec } from "../registry";

const ONE = { min: 1, max: 1, numeric: true };
const TWO = { min: 2, max: 2, numeric: true };
const to = (d: InspectionChart) => toEchartsOption(d);
const stage = (s?: string) => (s ? { stageLabel: s } : {});

const specs: ChartSpec<InspectionChart>[] = [
  {
    kind: "histogram",
    label: "Histogram",
    purpose: "data",
    doc: "Counts in equal-width bins (Freedman–Diaconis by default); bars span their bin edges.",
    inputs: { columns: ONE, needs: ["dataset"] },
    options: [{ name: "binCount", type: "int", default: null, nullable: true, min: 1, doc: "Empty: Freedman–Diaconis rule." }],
    compute: (ctx, r) => computeHistogram(ctx.exports, ctx.dataset!, r.columns[0]!, { ...stage(ctx.stageLabel), ...(r.options.binCount != null ? { binCount: r.options.binCount as number } : {}) }),
    toEcharts: to,
  },
  { kind: "boxplot", label: "Box plot", purpose: "data", doc: "Quartiles (type 7), whiskers at 1.5 IQR, outliers as points.", inputs: { columns: ONE, needs: ["dataset"] }, options: [], compute: (ctx, r) => computeBoxPlot(ctx.exports, ctx.dataset!, r.columns[0]!, stage(ctx.stageLabel)), toEcharts: to },
  { kind: "missing_bars", label: "Missing values by column", purpose: "data", doc: "Count of missing cells per column.", inputs: { needs: ["dataset"] }, options: [], compute: (ctx) => computeMissingBars(ctx.dataset!, stage(ctx.stageLabel)), toEcharts: to },
  { kind: "scatter", label: "Scatter", purpose: "data", doc: "Two numeric columns, complete pairs.", inputs: { columns: TWO, needs: ["dataset"] }, options: [], compute: (ctx, r) => computeScatter(ctx.dataset!, r.columns[0]!, r.columns[1]!, stage(ctx.stageLabel)), toEcharts: to },
  {
    kind: "categorical_bars",
    label: "Category counts",
    purpose: "data",
    doc: "Most frequent categories, the rest summed as other.",
    inputs: { columns: { min: 1, max: 1, numeric: false }, needs: ["dataset"] },
    options: [{ name: "topN", type: "int", default: 20, min: 1 }],
    compute: (ctx, r) => computeCategoricalBars(ctx.dataset!, r.columns[0]!, { ...stage(ctx.stageLabel), topN: r.options.topN as number }),
    toEcharts: to,
  },
  { kind: "ecdf", label: "Empirical CDF", purpose: "data", doc: "Right-continuous step function i/n.", inputs: { columns: ONE, needs: ["dataset"] }, options: [], compute: (ctx, r) => computeEcdf(ctx.exports, ctx.dataset!, r.columns[0]!, stage(ctx.stageLabel)), toEcharts: to },
  {
    kind: "qq_normal",
    label: "Normal Q-Q plot",
    purpose: "data",
    doc: "Sample quantiles against normal quantiles.",
    inputs: { columns: ONE, needs: ["dataset"] },
    options: [{ name: "plottingPosition", type: "enum", default: "hazen", choices: ["hazen", "blom"] }],
    compute: (ctx, r) => computeQqNormal(ctx.exports, ctx.dataset!, r.columns[0]!, { ...stage(ctx.stageLabel), plottingPosition: r.options.plottingPosition as "hazen" | "blom" }),
    toEcharts: to,
  },
  {
    kind: "violin",
    label: "Violin plot",
    purpose: "data",
    doc: "Mirrored Gaussian kernel density per group, with the quartile box inside.",
    inputs: { columns: ONE, groupBy: true, needs: ["dataset"] },
    options: [
      { name: "bandwidthRule", type: "enum", default: "scott", choices: ["scott", "silverman"] },
      { name: "bandwidthMode", type: "enum", default: "per_group", choices: ["per_group", "common"] },
      { name: "gridSize", type: "int", default: 64, min: 8, max: 512 },
    ],
    compute: (ctx, r) => computeViolin(ctx.exports, ctx.dataset!, r.columns[0]!, { ...stage(ctx.stageLabel), groupBy: r.groupBy, bandwidthRule: r.options.bandwidthRule as "scott" | "silverman", bandwidthMode: r.options.bandwidthMode as "per_group" | "common", gridSize: r.options.gridSize as number }),
    toEcharts: to,
  },
  {
    kind: "hexbin",
    label: "Hexagonal binning",
    purpose: "data",
    doc: "Counts in hexagons tiling the plane (axes normalised to [0, 1]), coloured by count.",
    inputs: { columns: TWO, needs: ["dataset"] },
    options: [{ name: "gridSize", type: "int", default: 20, min: 2, max: 100 }],
    compute: (ctx, r) => computeHexbin(ctx.dataset!, r.columns[0]!, r.columns[1]!, { ...stage(ctx.stageLabel), gridSize: r.options.gridSize as number }),
    toEcharts: to,
  },
  {
    kind: "dendrogram",
    label: "Dendrogram (data)",
    purpose: "data",
    doc: "Agglomerative clustering tree of the rows (seeded sample above maxSamples).",
    inputs: { columns: { min: 1, max: 50, numeric: true }, needs: ["dataset"] },
    options: [
      { name: "linkage", type: "enum", default: "ward", choices: ["ward", "complete", "average", "single"] },
      { name: "maxSamples", type: "int", default: 200, min: 2 },
    ],
    compute: (ctx, r) => computeDendrogram(ctx.exports, ctx.dataset!, r.columns, { ...stage(ctx.stageLabel), linkage: r.options.linkage as "ward", maxSamples: r.options.maxSamples as number }),
    toEcharts: to,
  },
  {
    kind: "residual_vs_feature",
    label: "Residuals vs a feature",
    purpose: "model",
    doc: "Test-row residuals (y − ŷ) of a regression model against one feature.",
    inputs: { columns: ONE, needs: ["dataset", "session"] },
    options: [],
    compute: (ctx, r) => computeResidualVsFeatureFromSession(ctx.dataset!, ctx.session!, r.columns[0]!, stage(ctx.stageLabel)),
    toEcharts: to,
  },
  { kind: "metric_bars", label: "Metrics (train vs test)", purpose: "model", doc: "One panel per metric, bars per partition.", inputs: { needs: ["dataset", "session"] }, options: [], compute: (ctx) => computeMetricBarsFromSession(ctx.dataset!, ctx.session!, stage(ctx.stageLabel)), toEcharts: to },
  {
    kind: "correlation_heatmap",
    label: "Correlation matrix",
    purpose: "data",
    doc: "Pairwise-complete correlations on a symmetric, colour-blind-safe diverging scale.",
    inputs: { columns: { min: 0, max: 200, numeric: true }, needs: ["dataset"] },
    options: [{ name: "method", type: "enum", default: "pearson", choices: ["pearson", "spearman", "kendall"] }],
    compute: (ctx, r) => computeCorrelationHeatmap(ctx.exports, ctx.dataset!, { ...stage(ctx.stageLabel), method: r.options.method as "pearson", ...(r.columns.length ? { columns: r.columns } : {}) }),
    toEcharts: to,
  },
];

for (const s of specs) registerChart(s);
