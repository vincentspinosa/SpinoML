/**
 * Large-data policy for charts. One place for the limits: point charts draw a
 * seeded sample beyond POINT_SAMPLE rows; ECharts' large mode and LTTB down-sampling switch on
 * beyond the render thresholds.
 */
import type { EChartsOption } from "echarts";

export const LARGE_DATA = {
  /** Scatter / ICE: seeded sample size beyond this many rows (the "sample" PRNG stream). */
  POINT_SAMPLE: 5000,
  /** Scatter series with more points than this use ECharts large mode (no per-point hover styling). */
  LARGE_MODE_THRESHOLD: 2000,
  /** Line series with more points than this are down-sampled on screen (LTTB); data stays complete. */
  LTTB_THRESHOLD: 5000,
} as const;

/** The more points, the smaller: dense zones stay apart from the others. */
export const dots = (n: number, size: number) => (n <= 500 ? { size, opacity: 0.75 } : n <= 2000 ? { size: Math.min(size, 5), opacity: 0.5 } : { size: 2, opacity: 0.7 });

type Series = Record<string, unknown> & { type?: string; data?: unknown[] };
/** Switch on large mode / LTTB sampling for big series (mutates and returns the option). */
export function applyLargeDataPolicy(option: EChartsOption): EChartsOption {
  const list = (Array.isArray(option.series) ? option.series : option.series ? [option.series] : []) as Series[];
  // A bar is read by its length: its axis starts at 0, also when every value is far from 0.
  const axes = (a: unknown) => (Array.isArray(a) ? a : a ? [a] : []) as Array<{ type?: string; scale?: boolean }>;
  for (const s of list as Array<Series & { type?: string; xAxisIndex?: number; yAxisIndex?: number }>) {
    if (s.type !== "bar") continue;
    const x = axes(option.xAxis)[s.xAxisIndex ?? 0];
    const y = axes(option.yAxis)[s.yAxisIndex ?? 0];
    const lengths = y?.type === "category" ? x : x?.type === "category" ? y : undefined;
    if (lengths?.scale) lengths.scale = false;
  }
  for (const s of list) {
    const n = Array.isArray(s.data) ? s.data.length : 0;
    if (s.type === "scatter" && n > LARGE_DATA.LARGE_MODE_THRESHOLD) {
      s.large = true;
      s.largeThreshold = LARGE_DATA.LARGE_MODE_THRESHOLD;
    }
    if (s.type === "line" && n > LARGE_DATA.LTTB_THRESHOLD) {
      s.sampling = "lttb";
      s.showSymbol = false;
    }
  }
  return option;
}
