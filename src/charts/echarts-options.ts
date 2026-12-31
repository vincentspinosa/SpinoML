/**
 * Map scientific chart records to Apache ECharts 6.1.0 options.
 * Colors resolve from CSS variables in palette.css — no hex literals here.
 */

import type { WebShape } from "./web-option";
import type { EChartsOption } from "echarts";
import type { BasicChart } from "./types";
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

/** A colour (#rrggbb) mixed with white: 0 is the colour, 1 is white. */
const lighter = (hex: string, share: number) => `#${[1, 3, 5].map((i) => Math.round(parseInt(hex.slice(i, i + 2), 16) * (1 - share) + 255 * share).toString(16).padStart(2, "0")).join("")}`;

type RenderApi = {
  value: (dim: number) => number;
  coord: (v: number[]) => number[];
  size: (v: number[]) => number[];
  style: (o?: Record<string, unknown>) => Record<string, unknown>;
  visual: (k: string) => unknown;
};

export function toEchartsOption(chart: BasicChart): EChartsOption {
  const c = chartPalette();
  const BLUE = c.blue;
  const BLACK = c.black;
  const WHITE = c.white;
  switch (chart.kind) {
    case "histogram": {
      const colName = chart.columnNames[0] ?? "value";
      const edges = chart.binEdges;
      return {
        ...baseOption(`Histogram: ${colName} (${chart.binCount} bins)`),
        xAxis: { type: "value", name: colName, min: edges[0], max: edges[edges.length - 1], axisLabel: { showMinLabel: edges[0] === 0, showMaxLabel: false } },
        yAxis: { type: "value", name: "count", minInterval: 1 },
        series: [
          {
            type: "custom",
            shape: { kind: "bars", color: BLUE, opacity: 1, border: WHITE } satisfies WebShape,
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
    case "missing_bars":
      return {
        ...baseOption(`Missing values by column`),
        xAxis: {
          type: "category",
          data: chart.columns,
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
    case "categorical_bars": {
      const colName = chart.columnNames[0] ?? "category";
      return {
        ...baseOption(
          `Categories: ${colName} (top ${chart.topN})`,
        ),
        xAxis: {
          type: "category",
          data: chart.categories,
        },
        yAxis: { type: "value", name: "count", minInterval: 1 },
        series: [
          {
            type: "bar",
            data: chart.counts,
            itemStyle: { color: BLUE },
          },
        ],
      };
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
          `Hexbin: ${xName} vs ${yName} (grid=${chart.gridSize})`,
        ),
        // One hexagon beyond the values, on each side: none is cut.
        xAxis: valueAxis(xName, x1 > x0 ? { min: x0 - rx, max: x1 + rx } : {}),
        yAxis: valueAxis(yName, y1 > y0 ? { min: y0 - ry, max: y1 + ry } : {}),
        // From a light blue: a hexagon that holds one row is seen on the white.
        visualMap: { min: 1, max: maxC, dimension: 2, calculable: true, inRange: { color: [lighter(BLUE, 0.8), BLUE] } },
        series: [
          {
            type: "custom",
            shape: { kind: "hexagons", radius: chart.hexRadius } satisfies WebShape,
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
    case "metric_bars": {
      // One line per metric. A metric between 0 and 1 is drawn as it is; another one as a share of its largest value.
      const names = [...new Set(chart.metrics.map((m) => m.name))];
      const seriesNames = [...new Set(chart.metrics.map((m) => m.series))];
      const largest = new Map(names.map((n) => [n, Math.max(1, ...chart.metrics.filter((m) => m.name === n).map((m) => Math.abs(m.value)))]));
      const arrow = (n: string) => (chart.metrics.find((m) => m.name === n)!.direction === "higher_better" ? "↑" : "↓");
      const lowest = Math.min(0, ...chart.metrics.map((m) => m.value / largest.get(m.name)!));
      return {
        ...baseOption(`Metrics (${chart.modelLabel})${chart.nSplits > 1 ? ` · mean of ${chart.nSplits} splits` : ""}`),
        color: c.series,
        legend: { bottom: 0 },
        graphic: [{ type: "text", left: "center", bottom: 6, style: { text: `↑ higher is better, ↓ lower is better.${[...largest.values()].some((v) => v > 1) ? " Above 1, a bar is a share of the metric's largest value." : ""}`, fill: BLACK, fontSize: 11 } }],
        // The numbers are written at the end of the bars: they need room after 1.
        xAxis: { type: "value", min: lowest < 0 ? Math.floor(lowest * 5) / 5 : 0, max: 1.15, show: false },
        yAxis: { type: "category", data: names.map((n) => `${n} ${arrow(n)}`), inverse: true, axisTick: { show: false }, axisLine: { onZero: true } },
        series: seriesNames.map((sn) => ({
          name: sn,
          type: "bar" as const,
          barMaxWidth: 14,
          barGap: "10%",
          encode: { x: 2, y: 0 },
          label: { show: true, fontSize: 10 },
          // [metric, its value, the length of the bar]
          data: names.flatMap((n) => {
            const m = chart.metrics.find((x) => x.name === n && x.series === sn);
            if (!m) return [];
            return [{ value: [`${n} ${arrow(n)}`, m.value, m.value / largest.get(n)!], label: { formatter: Number(m.value.toPrecision(3)).toString(), position: m.value < 0 ? "left" : "right" } }];
          }),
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
          `Correlation (${chart.method})`,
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
        xAxis: {
          type: "category",
          data: chart.columnNames,
          splitArea: { show: true },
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
    default: {
      const _e: never = chart;
      throw new Error(`Unsupported chart: ${JSON.stringify(_e)}`);
    }
  }
}
