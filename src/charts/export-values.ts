/**
 * CSV export of plotted values (MET-17). Does not change source data.
 */

import type { InspectionChart } from "./types";

function esc(cell: string): string {
  if (/[",\n\r]/.test(cell)) return `"${cell.replace(/"/g, '""')}"`;
  return cell;
}

export function chartValuesToCsv(chart: InspectionChart): string {
  const lines: string[] = [];
  lines.push(`# kind=${chart.kind}`);
  lines.push(`# dataset=${chart.datasetId}@v${chart.datasetVersion}`);
  lines.push(`# fingerprint=${chart.datasetFingerprint}`);
  lines.push(`# stage=${chart.stageLabel}`);
  lines.push(`# columns=${chart.columnNames.join("|")}`);

  switch (chart.kind) {
    case "histogram":
      lines.push("bin_left,bin_right,count");
      for (let i = 0; i < chart.counts.length; i++) {
        lines.push(
          `${chart.binEdges[i]},${chart.binEdges[i + 1]},${chart.counts[i]}`,
        );
      }
      break;
    case "boxplot":
      lines.push("stat,value");
      lines.push(`whisker_low,${chart.whiskerLow}`);
      lines.push(`q1,${chart.q1}`);
      lines.push(`q2,${chart.q2}`);
      lines.push(`q3,${chart.q3}`);
      lines.push(`whisker_high,${chart.whiskerHigh}`);
      for (const o of chart.outliers) lines.push(`outlier,${o}`);
      break;
    case "missing_bars":
      lines.push("column,missing_count,row_count");
      for (let i = 0; i < chart.columns.length; i++) {
        lines.push(
          `${esc(chart.columns[i]!)},${chart.missingCounts[i]},${chart.rowCount}`,
        );
      }
      break;
    case "scatter":
      lines.push("x,y,row_index");
      for (let i = 0; i < chart.x.length; i++) {
        lines.push(`${chart.x[i]},${chart.y[i]},${chart.rowIndices[i]}`);
      }
      break;
    case "categorical_bars":
      lines.push("category,count");
      for (let i = 0; i < chart.categories.length; i++) {
        lines.push(`${esc(chart.categories[i]!)},${chart.counts[i]}`);
      }
      break;
    case "ecdf":
      lines.push("x,F");
      for (let i = 0; i < chart.x.length; i++) {
        lines.push(`${chart.x[i]},${chart.f[i]}`);
      }
      break;
    case "qq_normal":
      lines.push("theoretical,sample");
      for (let i = 0; i < chart.theoretical.length; i++) {
        lines.push(`${chart.theoretical[i]},${chart.sample[i]}`);
      }
      lines.push(`# plotting_position=${chart.plottingPosition}`);
      if (chart.referenceLine) {
        lines.push(
          `# reference_line_q1_q3 intercept=${chart.referenceLine.intercept} slope=${chart.referenceLine.slope}`,
        );
      }
      break;
    case "violin":
      lines.push(
        ["x", ...chart.groupLabels.map((g) => esc(g))].join(","),
      );
      for (let i = 0; i < chart.grid.length; i++) {
        lines.push(
          [
            chart.grid[i],
            ...chart.densities.map((d) => d[i]),
          ].join(","),
        );
      }
      lines.push(`# bandwidth_rule=${chart.bandwidthRule}`);
      lines.push(`# bandwidth_mode=${chart.bandwidthMode}`);
      lines.push(`# bandwidths=${chart.bandwidths.join("|")}`);
      break;
    case "hexbin":
      lines.push("center_x,center_y,count");
      for (let i = 0; i < chart.counts.length; i++) {
        lines.push(
          `${chart.centersX[i]},${chart.centersY[i]},${chart.counts[i]}`,
        );
      }
      lines.push(`# hex_radius_normalized=${chart.hexRadius}`);
      lines.push(`# grid_size=${chart.gridSize}`);
      break;
    case "pair_plot":
      for (const p of chart.pairs) {
        lines.push(`# pair=${esc(p.xCol)}|${esc(p.yCol)}`);
        lines.push("x,y");
        for (let i = 0; i < p.x.length; i++) {
          lines.push(`${p.x[i]},${p.y[i]}`);
        }
      }
      break;
    case "dendrogram":
      lines.push("leaf_order_index,sample_index");
      chart.leafOrder.forEach((s, i) => lines.push(`${i},${s}`));
      lines.push("x0,y0,x1,y1");
      for (const s of chart.segments) {
        lines.push(`${s[0]},${s[1]},${s[2]},${s[3]}`);
      }
      lines.push(`# linkage=${chart.linkage}`);
      if (chart.nCompleteRows > chart.nSamples) {
        lines.push(`# sampled=${chart.nSamples}/${chart.nCompleteRows} seed=${chart.sampleSeed}`);
      }
      lines.push(`# linkage=${chart.linkage}`);
      break;
    case "residual_vs_feature":
      lines.push("feature,residual,row_index");
      for (let i = 0; i < chart.feature.length; i++) {
        lines.push(
          `${chart.feature[i]},${chart.residual[i]},${chart.rowIndices[i]}`,
        );
      }
      lines.push(`# model=${chart.modelLabel}`);
      lines.push(`# residual=truth-prediction`);
      break;
    case "metric_bars":
      lines.push("metric,series,value,direction");
      for (const m of chart.metrics) {
        lines.push(
          `${esc(m.name)},${esc(m.series)},${m.value},${m.direction}`,
        );
      }
      lines.push(`# model=${chart.modelLabel}`);
      break;
    case "correlation_heatmap":
      lines.push(`# method=${chart.method}`);
      lines.push(
        ["row", "col", "r", "pairwise_n", "undefined_reason"].join(","),
      );
      for (let i = 0; i < chart.matrix.length; i++) {
        for (let j = 0; j < chart.matrix.length; j++) {
          const v = chart.matrix[i]![j];
          lines.push(
            [
              esc(chart.columnNames[i]!),
              esc(chart.columnNames[j]!),
              v == null ? "" : String(v),
              String(chart.pairwiseCounts[i]![j]),
              esc(chart.undefinedReasons[i]![j] ?? ""),
            ].join(","),
          );
        }
      }
      break;
    case "profile_table":
      lines.push(
        "kind,column,count,missing,mean,sample_std,min,q1,q2,q3,max,skewness,top_levels",
      );
      for (const r of chart.numericRows) {
        lines.push(
          [
            "numeric",
            esc(r.column),
            r.count,
            r.missing,
            r.mean ?? "",
            r.sampleStd ?? "",
            r.min ?? "",
            r.q1 ?? "",
            r.q2 ?? "",
            r.q3 ?? "",
            r.max ?? "",
            r.skewness ?? "",
            "",
          ].join(","),
        );
      }
      for (const r of chart.categoricalRows) {
        lines.push(
          [
            "categorical",
            esc(r.column),
            r.count,
            r.missing,
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            esc(r.topLevels),
          ].join(","),
        );
      }
      break;
    default: {
      const _e: never = chart;
      throw new Error(`Unsupported chart export: ${JSON.stringify(_e)}`);
    }
  }
  return lines.join("\n") + "\n";
}
