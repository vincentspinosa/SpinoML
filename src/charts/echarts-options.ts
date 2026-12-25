/**
 * Map scientific chart records to Apache ECharts 6.1.0 options (F-56 / SPI-54).
 * Colors resolve from CSS variables in palette.css — no hex literals here.
 */

import type { EChartsOption } from "echarts";
import type { InspectionChart } from "./types";
import { chartPalette } from "../styles/palette";

function baseOption(title: string): EChartsOption {
  const c = chartPalette();
  return {
    title: {
      text: title,
      left: "center",
      textStyle: { color: c.black, fontSize: 14, fontWeight: 600 },
    },
    backgroundColor: c.white,
    textStyle: { color: c.black },
    grid: { left: 48, right: 24, top: 48, bottom: 40 },
    tooltip: { trigger: "item" },
  };
}

/** Value axis that fits the data range (ECharts `scale`); count axes keep their zero. */
function valueAxis(name?: string, extra: Record<string, unknown> = {}): Record<string, unknown> {
  return { type: "value", scale: true, ...(name !== undefined ? { name } : {}), ...extra };
}

type RenderApi = {
  value: (dim: number) => number;
  coord: (v: number[]) => number[];
  size: (v: number[]) => number[];
  style: (o?: Record<string, unknown>) => Record<string, unknown>;
  visual: (k: string) => unknown;
};

const SQRT3 = Math.sqrt(3);

export function toEchartsOption(chart: InspectionChart): EChartsOption {
  const c = chartPalette();
  const BLUE = c.blue;
  const BLACK = c.black;
  const WHITE = c.white;
  switch (chart.kind) {
    case "histogram": {
      const colName = chart.columnNames[0] ?? "value";
      const edges = chart.binEdges;
      return {
        ...baseOption(
          `Histogram: ${colName} (${chart.rule}, ${chart.binCount} bins) · ${chart.stageLabel}`,
        ),
        xAxis: { type: "value", name: colName, min: edges[0], max: edges[edges.length - 1] },
        yAxis: { type: "value", name: "count", nameLocation: "middle", nameGap: 32, minInterval: 1 },
        series: [
          {
            type: "custom",
            // Bars drawn edge to edge over [edge_i, edge_i+1): bins are intervals, not categories.
            renderItem: (_p: unknown, api: RenderApi) => {
              const lo = api.coord([api.value(0), 0]);
              const hi = api.coord([api.value(1), api.value(2)]);
              return { type: "rect", shape: { x: lo[0]!, y: hi[1]!, width: hi[0]! - lo[0]!, height: lo[1]! - hi[1]! }, style: { fill: BLUE, stroke: WHITE, lineWidth: 0.5 } };
            },
            encode: { x: [0, 1], y: 2 },
            data: chart.counts.map((cnt, i) => [edges[i]!, edges[i + 1]!, cnt]),
          },
        ],
      } as EChartsOption;
    }
    case "boxplot": {
      const box = [
        chart.whiskerLow,
        chart.q1,
        chart.q2,
        chart.q3,
        chart.whiskerHigh,
      ];
      const colName = chart.columnNames[0] ?? "value";
      return {
        ...baseOption(
          `Box plot: ${colName} (type-7, 1.5 IQR) · ${chart.stageLabel}`,
        ),
        xAxis: { type: "category", data: [colName] },
        yAxis: valueAxis(),
        series: [
          {
            type: "boxplot",
            data: [box],
            itemStyle: { color: WHITE, borderColor: BLUE },
          },
          {
            type: "scatter",
            data: chart.outliers.map((v) => [0, v]),
            symbolSize: 6,
            itemStyle: { color: BLACK },
          },
        ],
      };
    }
    case "missing_bars":
      return {
        ...baseOption(`Missing values by column · ${chart.stageLabel}`),
        xAxis: {
          type: "category",
          data: chart.columns,
          axisLabel: { rotate: chart.columns.length > 8 ? 35 : 0 },
        },
        yAxis: { type: "value", name: "missing", minInterval: 1 },
        series: [
          {
            type: "bar",
            data: chart.missingCounts,
            itemStyle: { color: BLUE },
          },
        ],
      };
    case "scatter": {
      const xName = chart.columnNames[0] ?? "x";
      const yName = chart.columnNames[1] ?? "y";
      return {
        ...baseOption(`Scatter: ${xName} vs ${yName} · ${chart.stageLabel}`),
        xAxis: valueAxis(xName),
        yAxis: valueAxis(yName),
        series: [
          {
            type: "scatter",
            data: chart.x.map((xv, i) => [xv, chart.y[i]!]),
            symbolSize: 8,
            itemStyle: { color: BLUE, opacity: 0.75 },
          },
        ],
      };
    }
    case "categorical_bars": {
      const colName = chart.columnNames[0] ?? "category";
      return {
        ...baseOption(
          `Categories: ${colName} (top ${chart.topN}) · ${chart.stageLabel}`,
        ),
        xAxis: {
          type: "category",
          data: chart.categories,
          axisLabel: { rotate: chart.categories.length > 6 ? 30 : 0 },
        },
        yAxis: { type: "value", name: "count", nameLocation: "middle", nameGap: 32, minInterval: 1 },
        series: [
          {
            type: "bar",
            data: chart.counts,
            itemStyle: { color: BLUE },
          },
        ],
      };
    }
    case "ecdf": {
      const colName = chart.columnNames[0] ?? "value";
      return {
        ...baseOption(
          `ECDF: ${colName} (n=${chart.nFinite}) · ${chart.stageLabel}`,
        ),
        xAxis: valueAxis(colName),
        yAxis: { type: "value", name: "F̂(x)", min: 0, max: 1 },
        series: [
          {
            type: "line",
            step: "end",
            showSymbol: false,
            data: chart.x.map((xv, i) => [xv, chart.f[i]!]),
            lineStyle: { color: BLUE, width: 2 },
          },
        ],
      };
    }
    case "qq_normal": {
      const colName = chart.columnNames[0] ?? "value";
      return {
        ...baseOption(
          `Normal Q-Q: ${colName} (n=${chart.nFinite}) · ${chart.stageLabel}`,
        ),
        xAxis: valueAxis("Theoretical quantiles"),
        yAxis: valueAxis("Sample quantiles"),
        series: [
          {
            type: "scatter",
            symbolSize: 6,
            data: chart.theoretical.map((t, i) => [t, chart.sample[i]!]),
            itemStyle: { color: BLUE, opacity: 0.85 },
          },
        ],
      };
    }
    case "violin": {
      const colors = c.series;
      const colName = chart.columnNames[0] ?? "value";
      const maxDens = Math.max(1e-300, ...chart.densities.flat());
      const groups = chart.groupLabels;
      return {
        ...baseOption(
          `Violin (Gaussian KDE, ${chart.bandwidthRule}): ${colName} · ${chart.stageLabel}`,
        ),
        xAxis: { type: "category", data: groups },
        yAxis: valueAxis(colName),
        series: [
          {
            type: "custom",
            // One mirrored density per group around its category, width ∝ density.
            renderItem: (params: { dataIndex: number }, api: RenderApi) => {
              const gi = params.dataIndex;
              const dens = chart.densities[gi] ?? [];
              const half = api.size([1, 0])[0]! * 0.42;
              const color = colors[gi % colors.length] ?? BLUE;
              const right: number[][] = [];
              const left: number[][] = [];
              chart.grid.forEach((y, i) => {
                const p = api.coord([gi, y]);
                const w = (half * (dens[i] ?? 0)) / maxDens;
                right.push([p[0]! + w, p[1]!]);
                left.push([p[0]! - w, p[1]!]);
              });
              const children: Array<Record<string, unknown>> = [
                { type: "polygon", shape: { points: [...right, ...left.reverse()] }, style: { fill: color, opacity: 0.35, stroke: color, lineWidth: 1 } },
              ];
              const q = chart.quartiles?.[gi];
              if (q && q.every((v) => Number.isFinite(v))) {
                const a1 = api.coord([gi, q[0]]);
                const a3 = api.coord([gi, q[2]]);
                const m = api.coord([gi, q[1]]);
                const bw = Math.max(3, half * 0.12);
                children.push({ type: "rect", shape: { x: a3[0]! - bw, y: a3[1]!, width: 2 * bw, height: a1[1]! - a3[1]! }, style: { fill: BLACK, opacity: 0.75 } });
                children.push({ type: "line", shape: { x1: m[0]! - bw, y1: m[1]!, x2: m[0]! + bw, y2: m[1]! }, style: { stroke: WHITE, lineWidth: 2 } });
              }
              return { type: "group", children };
            },
            data: groups.map((_, gi) => [gi, chart.grid[0] ?? 0]),
          },
        ],
      } as EChartsOption;
    }
    case "hexbin": {
      const maxC = Math.max(1, ...chart.counts);
      const xName = chart.columnNames[0] ?? "x";
      const yName = chart.columnNames[1] ?? "y";
      const [x0, x1] = chart.xRange ?? [0, 1];
      const [y0, y1] = chart.yRange ?? [0, 1];
      const rx = chart.hexRadius * (x1 - x0);
      const ry = chart.hexRadius * (y1 - y0);
      return {
        ...baseOption(
          `Hexbin: ${xName} vs ${yName} (grid=${chart.gridSize}) · ${chart.stageLabel}`,
        ),
        xAxis: valueAxis(xName),
        yAxis: valueAxis(yName),
        visualMap: { min: 1, max: maxC, dimension: 2, calculable: true, orient: "vertical", right: 0, top: "middle", inRange: { color: [WHITE, BLUE] } },
        grid: { left: 56, right: 80, top: 48, bottom: 40 },
        series: [
          {
            type: "custom",
            // Pointy-top hexagons tiling the plane (radius in normalised units, scaled per axis).
            renderItem: (_p: unknown, api: RenderApi) => {
              const cx = api.value(0);
              const cy = api.value(1);
              const pts: number[][] = [];
              for (let k = 0; k < 6; k++) {
                const t = (Math.PI / 180) * (60 * k + 30);
                pts.push(api.coord([cx + rx * Math.cos(t), cy + ry * Math.sin(t)]));
              }
              return { type: "polygon", shape: { points: pts }, style: { fill: api.visual("color") as string, stroke: WHITE, lineWidth: 0.5 } };
            },
            encode: { x: 0, y: 1 },
            data: chart.centersX.map((cx, i) => [cx, chart.centersY[i]!, chart.counts[i]!]),
          },
        ],
      } as EChartsOption;
    }
    case "pair_plot": {
      const n = chart.columns.length;
      const pairIndex = (i: number, j: number) => {
        // upper triangle index for i<j
        let k = 0;
        for (let a = 0; a < n; a++) {
          for (let b = a + 1; b < n; b++) {
            if (a === i && b === j) return k;
            k++;
          }
        }
        return -1;
      };
      const grids: EChartsOption["grid"] = [];
      const xAxes: object[] = [];
      const yAxes: object[] = [];
      const series: object[] = [];
      const cell = 100 / n;
      for (let row = 0; row < n; row++) {
        for (let col = 0; col < n; col++) {
          const gi = row * n + col;
          grids.push({
            left: `${col * cell + 2}%`,
            top: `${row * cell + 8}%`,
            width: `${cell - 3}%`,
            height: `${cell - 3}%`,
          });
          xAxes.push({
            type: "value",
            gridIndex: gi,
            show: row === n - 1,
            name: row === n - 1 ? chart.columns[col] : undefined,
            nameLocation: "middle",
            nameGap: 22,
          });
          yAxes.push({
            type: "value",
            gridIndex: gi,
            show: col === 0,
            name: col === 0 ? chart.columns[row] : undefined,
            nameLocation: "middle",
            nameGap: 28,
          });
          if (row === col) {
            series.push({
              type: "scatter",
              xAxisIndex: gi,
              yAxisIndex: gi,
              data: [],
              silent: true,
            });
          } else {
            const i = Math.min(row, col);
            const j = Math.max(row, col);
            const p = chart.pairs[pairIndex(i, j)]!;
            const swap = row > col;
            series.push({
              type: "scatter",
              xAxisIndex: gi,
              yAxisIndex: gi,
              symbolSize: 4,
              data: p.x.map((xv, k) =>
                swap ? [p.y[k]!, xv] : [xv, p.y[k]!],
              ),
              itemStyle: { color: BLUE, opacity: 0.7 },
            });
          }
        }
      }
      return {
        ...baseOption(
          `Pair plot (n=${chart.nRows}, ${n} cols) · ${chart.stageLabel}`,
        ),
        grid: grids,
        xAxis: xAxes,
        yAxis: yAxes,
        series,
        tooltip: { trigger: "item" },
      };
    }
    case "dendrogram": {
      return {
        ...baseOption(
          `Dendrogram (${chart.linkage}, n=${chart.nSamples}) · ${chart.stageLabel}`,
        ),
        xAxis: {
          type: "value",
          name: "leaf index",
          min: -0.5,
          max: chart.leafOrder.length - 0.5,
        },
        yAxis: { type: "value", name: "distance" },
        series: chart.segments.map((s) => ({
          type: "line" as const,
          showSymbol: false,
          data: [
            [s[0]!, s[1]!],
            [s[2]!, s[3]!],
          ],
          lineStyle: { color: BLUE, width: 1.5 },
          silent: true,
        })),
      };
    }
    case "residual_vs_feature": {
      return {
        ...baseOption(
          `Residual vs ${chart.featureName} (${chart.modelLabel}) · ${chart.stageLabel}`,
        ),
        xAxis: valueAxis(chart.featureName),
        yAxis: valueAxis("residual (y − ŷ)"),
        series: [
          {
            type: "scatter",
            symbolSize: 7,
            data: chart.feature.map((f, i) => [f, chart.residual[i]!]),
            itemStyle: { color: BLUE, opacity: 0.8 },
            markLine: {
              symbol: "none",
              data: [{ yAxis: 0 }],
              lineStyle: { color: BLACK, type: "dashed" },
            },
          },
        ],
      };
    }
    case "metric_bars": {
      // Small multiples: one panel per metric (each with its own scale), bars per series.
      const names = [...new Set(chart.metrics.map((m) => m.name))];
      const seriesNames = [...new Set(chart.metrics.map((m) => m.series))];
      const cols = Math.min(names.length, 3);
      const rows = Math.ceil(names.length / cols);
      const w = 100 / cols;
      const h = 82 / rows;
      return {
        ...baseOption(`Metrics (${chart.modelLabel}) · ${chart.stageLabel}`),
        legend: { data: seriesNames, bottom: 0 },
        grid: names.map((_, i) => ({ left: `${(i % cols) * w + 6}%`, top: `${Math.floor(i / cols) * h + 12}%`, width: `${w - 10}%`, height: `${h - 12}%` })),
        xAxis: names.map((n, i) => {
          const d = chart.metrics.find((m) => m.name === n)!.direction;
          return { type: "category", gridIndex: i, data: seriesNames, name: `${n} (${d === "higher_better" ? "↑ higher better" : "↓ lower better"})`, nameLocation: "middle", nameGap: 22 };
        }),
        yAxis: names.map((_, i) => ({ type: "value", gridIndex: i, scale: true })),
        series: names.map((n, i) => ({
          type: "bar" as const,
          xAxisIndex: i,
          yAxisIndex: i,
          data: seriesNames.map((sn, si) => ({ value: chart.metrics.find((m) => m.name === n && m.series === sn)?.value ?? null, itemStyle: { color: c.series[si % c.series.length] ?? BLUE } })),
        })),
      } as EChartsOption;
    }
    case "correlation_heatmap": {
      // Symmetric diverging scale (−1 … 0 … 1), colour-blind safe; labels switch to light text on dark cells.
      const data: Array<{ value: [number, number, number | string]; label: { color: string } }> = [];
      for (let i = 0; i < chart.matrix.length; i++) {
        for (let j = 0; j < chart.matrix.length; j++) {
          const v = chart.matrix[i]![j];
          data.push({ value: [j, i, v == null ? "-" : Number(v.toFixed(4))], label: { color: v != null && Math.abs(v) > 0.6 ? WHITE : BLACK } });
        }
      }
      return {
        ...baseOption(
          `Correlation (${chart.method}) · pairwise complete · ${chart.stageLabel}`,
        ),
        tooltip: {
          formatter: (params: unknown) => {
            const p = params as { data?: { value: [number, number, number | string] } };
            const d = p.data?.value;
            if (!d || !Array.isArray(d) || d.length < 3) return "";
            const x = chart.columnNames[d[0]] ?? "";
            const y = chart.columnNames[d[1]] ?? "";
            const reason = chart.undefinedReasons[d[1]]?.[d[0]];
            const n = chart.pairwiseCounts[d[1]]?.[d[0]] ?? 0;
            if (d[2] === "-") {
              return `${y} × ${x}<br/>undefined (${reason ?? "n/a"})<br/>n=${n}`;
            }
            return `${y} × ${x}<br/>r=${d[2]}<br/>n=${n}`;
          },
        },
        grid: { left: 80, right: 40, top: 48, bottom: 80 },
        xAxis: {
          type: "category",
          data: chart.columnNames,
          splitArea: { show: true },
          axisLabel: { rotate: 45 },
        },
        yAxis: {
          type: "category",
          data: chart.columnNames,
          splitArea: { show: true },
        },
        visualMap: {
          min: -1,
          max: 1,
          calculable: true,
          orient: "horizontal",
          left: "center",
          bottom: 0,
          inRange: {
            color: [...c.diverging],
          },
        },
        series: [
          {
            type: "heatmap",
            data,
            label: { show: chart.columnNames.length <= 8 },
            itemStyle: { borderColor: WHITE, borderWidth: 1 },
          },
        ],
      };
    }
    case "profile_table": {
      // Rendered as HTML table in the charts page host — ECharts placeholder title only.
      return {
        ...baseOption(`Profiling summary · ${chart.stageLabel}`),
        xAxis: { show: false },
        yAxis: { show: false },
        series: [],
        graphic: {
          type: "text",
          left: "center",
          top: "middle",
          style: {
            text: `${chart.numericRows.length} numeric · ${chart.categoricalRows.length} categorical\n(see profile table below chart)`,
            fill: BLACK,
            font: "14px sans-serif",
            align: "center",
          },
        },
      };
    }
    default: {
      const _e: never = chart;
      throw new Error(`Unsupported chart: ${JSON.stringify(_e)}`);
    }
  }
}
