/**
 * The option of a chart as plain JSON, for a web page: the shapes that a chart draws with a function
 * (`renderItem`, which JSON cannot hold) are drawn with ordinary ECharts lines, areas and symbols.
 * A custom series says what it draws in `shape`.
 */
import type { EChartsOption } from "echarts";
import { arr, layoutOption } from "./layout";

type Obj = Record<string, unknown>;

export type WebShape =
  /** Bars edge to edge: data [x from, x to, height]. */
  | { kind: "bars"; color?: string; opacity: number; border: string }
  /** Vertical intervals at x: data [x, low, high]. */
  | { kind: "intervals"; color: string; width: number; opacity: number }
  /** Horizontal intervals at y: data [y, low, high]. `cap`: the width of their ends. */
  | { kind: "intervalsAcross"; color: string; width: number; cap: number }
  /** Hexagons at [x, y, count], with their radii as shares of the axes' ranges. */
  | { kind: "hexagons"; radius: number };

const GAP = ["-", "-"];
const HEXAGON = "path://M0,-1L0.866,-0.5L0.866,0.5L0,1L-0.866,0.5L-0.866,-0.5Z";
/** The size of the texts in a page, in pixels. */
const WEB_FONT = 12;

/** `size`: the size of the drawing in the page, in pixels: the parts of the chart are placed for it. */
export function webOption(given: EChartsOption, size: { width: number; height: number } = { width: 640, height: 420 }): EChartsOption {
  const option = layoutOption(given, { ...size, fontSize: WEB_FONT });
  const grid = arr(option.grid)[0] ?? {};
  const inside = (total: number, a: string, b: string) => total - Number(grid[a] ?? 0) - Number(grid[b] ?? 0);
  const series = arr(option.series).map((s): Obj => {
    const shape = s.shape as WebShape | undefined;
    if (!shape) return s;
    const { renderItem: _f, encode: _e, shape: _s, data, type: _t, ...rest } = s;
    const rows = data as number[][];
    switch (shape.kind) {
      case "bars":
        return {
          ...rest,
          type: "line",
          showSymbol: false,
          data: rows.flatMap(([a, b, n]) => [[a, 0], [a, n], [b, n], [b, 0]]),
          lineStyle: { color: shape.border, width: 0.5 },
          areaStyle: { opacity: shape.opacity, ...(shape.color ? { color: shape.color } : {}) },
          ...(shape.color ? { itemStyle: { color: shape.color } } : {}),
        };
      case "intervals":
        return { ...rest, type: "line", showSymbol: false, data: rows.flatMap(([x, low, high]) => [[x, low], [x, high], GAP]), lineStyle: { color: shape.color, width: shape.width, opacity: shape.opacity }, itemStyle: { color: shape.color } };
      case "intervalsAcross":
        return {
          ...rest,
          type: "line",
          showSymbol: true,
          symbol: "rect",
          symbolSize: [1.5, shape.cap],
          data: rows.flatMap(([i, low, high]) => [[low, i], [high, i], GAP]),
          lineStyle: { color: shape.color, width: shape.width },
          itemStyle: { color: shape.color },
        };
      case "hexagons": {
        // They touch each other: the axes go one radius beyond the centres' range, on each side.
        const share = (2 * shape.radius) / (1 + 2 * shape.radius);
        return { ...rest, type: "scatter", symbol: HEXAGON, symbolSize: [Math.max(2, 0.866 * share * inside(size.width, "left", "right")), Math.max(2, share * inside(size.height, "top", "bottom"))], itemStyle: { opacity: 1 }, data: rows };
      }
    }
  });
  return { ...option, ...(series.length ? { series } : {}) } as unknown as EChartsOption;
}
