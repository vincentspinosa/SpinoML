/**
 * Charts of the report (ECharts options rendered to SVG by svg.ts). A first set chosen from the
 * model family; the chart registry of Phase 8 will provide them all.
 */
import type { EngineExports } from "../engine/types";
import type { ExperimentResult } from "../evaluation/protocol";
import type { MetricReport } from "../metrics/evaluate";
import type { MetricInput } from "../metrics/registry";
import { reliabilityCurve } from "../engine/metrics-calib-api";
import { chartPalette, type ChartPalette } from "../styles/palette";

export interface ReportChart {
  id: string;
  title: string;
  caption: string;
  option: Record<string, unknown>;
  width: number;
  height: number;
}

const MAX_POINTS = 2000;

function palette(): ChartPalette | null {
  try {
    return chartPalette();
  } catch {
    return null;
  }
}

export function buildReportCharts(ex: EngineExports, r: ExperimentResult, metrics: MetricReport | null, input: MetricInput | null): ReportChart[] {
  const pal = palette();
  const color = pal ? { color: pal.series } : {};
  const text = pal ? { textStyle: { color: pal.black } } : {};
  const base = { animation: false, ...color, ...text, grid: { left: 70, right: 30, top: 40, bottom: 50 } };
  const out: ReportChart[] = [];
  const primary = r.task === "regression" ? "r2" : r.task === "binary" || r.task === "multiclass" ? "accuracy" : null;

  // fold scores
  const set = r.summary.validation ? "validation" : "test";
  if (primary && r.splits.length > 1) {
    const vals = r.splits.map((s) => s.evals.find((e) => e.name === set)?.metrics[primary] ?? null);
    if (vals.every((v) => v !== null)) {
      out.push({
        id: "fold_scores",
        title: `${primary} per split (${set} rows)`,
        caption: "Spread across splits: how much the score depends on which rows were held out.",
        width: 640,
        height: 320,
        option: { ...base, xAxis: { type: "category", name: "split", data: r.splits.map((s) => (s.repeat ? `${s.repeat + 1}.${s.fold + 1}` : String(s.fold + 1))) }, yAxis: { type: "value", name: primary, scale: true }, series: [{ type: "bar", data: vals, markLine: { symbol: "none", data: [{ type: "average", name: "mean" }] } }] },
      });
    }
  }
  if (input?.yTrue && input.yPred && r.task === "regression") {
    const n = Math.min(input.yTrue.length, MAX_POINTS);
    const pts = Array.from({ length: n }, (_, i) => [input.yTrue![i]!, input.yPred![i]!]);
    let lo = Infinity;
    let hi = -Infinity;
    for (const [a, b] of pts) {
      lo = Math.min(lo, a!, b!);
      hi = Math.max(hi, a!, b!);
    }
    out.push({
      id: "predicted_vs_actual",
      title: "Predicted vs actual",
      caption: `Points on the diagonal are perfect predictions${input.yTrue.length > n ? ` (first ${n} of ${input.yTrue.length} rows)` : ""}.`,
      width: 560,
      height: 460,
      option: { ...base, xAxis: { type: "value", name: "actual", scale: true }, yAxis: { type: "value", name: "predicted", scale: true }, series: [{ type: "scatter", symbolSize: 4, data: pts }, { type: "line", symbol: "none", data: [[lo, lo], [hi, hi]], lineStyle: pal ? { color: pal.red, type: "dashed" } : { type: "dashed" } }] },
    });
    out.push({
      id: "residuals",
      title: "Residuals vs predicted",
      caption: "Residual = actual − predicted. A pattern or a funnel shape signals a misfit or unequal variance.",
      width: 560,
      height: 380,
      option: { ...base, xAxis: { type: "value", name: "predicted", scale: true }, yAxis: { type: "value", name: "residual", scale: true }, series: [{ type: "scatter", symbolSize: 4, data: pts.map(([a, b]) => [b, a! - b!]), markLine: { symbol: "none", data: [{ yAxis: 0 }] } }] },
    });
  }
  const conf = metrics?.details.confusionMatrix as number[][] | undefined;
  if (conf && r.labels) {
    const data = conf.flatMap((row, i) => row.map((v, j) => [j, i, v]));
    const max = Math.max(1, ...conf.flat());
    out.push({
      id: "confusion",
      title: "Confusion matrix",
      caption: "Rows: true class; columns: predicted class.",
      width: 520,
      height: 460,
      option: { ...base, grid: { left: 100, right: 30, top: 40, bottom: 80 }, xAxis: { type: "category", name: "predicted", data: r.labels }, yAxis: { type: "category", name: "true", data: r.labels, inverse: true }, visualMap: { min: 0, max, show: false, ...(pal ? { inRange: { color: [pal.white, pal.blue] } } : {}) }, series: [{ type: "heatmap", data, label: { show: true } }] },
    });
  }
  if (input?.yTrue && input.proba && r.task === "binary") {
    try {
      const p1 = input.yTrue.map((_, i) => input.proba![2 * i + 1]!);
      const c = reliabilityCurve(ex, input.yTrue, p1, { nBins: 10 });
      out.push({
        id: "reliability",
        title: "Reliability diagram",
        caption: "Observed share of the positive class per bin of predicted probability; the diagonal is perfect calibration.",
        width: 520,
        height: 440,
        option: { ...base, xAxis: { type: "value", name: "mean predicted probability", min: 0, max: 1 }, yAxis: { type: "value", name: "observed share", min: 0, max: 1 }, series: [{ type: "line", data: c.bins.map((b) => [b.meanPredicted, b.fractionPositive]) }, { type: "line", symbol: "none", data: [[0, 0], [1, 1]], lineStyle: { type: "dashed" } }] },
      });
    } catch {
      /* undefined (one class): no diagram */
    }
  }
  // importances
  const intro = r.final.introspection ?? {};
  let imp: Array<[string, number]> | null = null;
  let impTitle = "";
  if (r.permutationImportance) {
    imp = r.permutationImportance.features.map((f, j) => [f, r.permutationImportance!.mean[j]!]);
    impTitle = "Permutation importance (mean score drop)";
  } else if (intro.importances && typeof intro.importances === "object") {
    imp = Object.entries(intro.importances as Record<string, number>);
    impTitle = "Feature importances";
  } else if (intro.coefficients && typeof intro.coefficients === "object" && !Array.isArray(intro.coefficients)) {
    imp = Object.entries(intro.coefficients as Record<string, number>);
    impTitle = "Coefficients (scale-dependent)";
  }
  if (imp && imp.length) {
    const top = imp.filter(([, v]) => Number.isFinite(v)).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 20).reverse();
    out.push({
      id: "importances",
      title: impTitle,
      caption: imp.length > 20 ? `Top 20 of ${imp.length} by absolute value.` : "",
      width: 640,
      height: Math.max(220, 26 * top.length + 80),
      option: { ...base, grid: { left: 160, right: 40, top: 30, bottom: 40 }, xAxis: { type: "value" }, yAxis: { type: "category", data: top.map(([f]) => f) }, series: [{ type: "bar", data: top.map(([, v]) => v) }] },
    });
  }
  const sizes = metrics?.details.clusterSizes as Record<string, number> | undefined;
  if (sizes) {
    const e = Object.entries(sizes);
    out.push({ id: "cluster_sizes", title: "Cluster sizes", caption: "Rows per cluster (−1: noise).", width: 560, height: 320, option: { ...base, xAxis: { type: "category", data: e.map(([c]) => c) }, yAxis: { type: "value", name: "rows" }, series: [{ type: "bar", data: e.map(([, v]) => v) }] } });
  }
  return out;
}
