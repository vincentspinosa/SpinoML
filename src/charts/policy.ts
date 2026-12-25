/**
 * Large-data policy for charts (engines plan 8.4). One place for the limits: point charts draw a
 * seeded sample beyond POINT_SAMPLE rows; ECharts' large mode and LTTB down-sampling switch on
 * beyond the render thresholds; very large scatters suggest a density chart instead.
 */
import type { EChartsOption } from "echarts";

export const LARGE_DATA = {
  /** Scatter / strip / ICE: seeded sample size beyond this many rows (the "sample" PRNG stream). */
  POINT_SAMPLE: 5000,
  /** Parallel coordinates and pair plots: default sample. */
  LINE_ROWS_SAMPLE: 2000,
  /** Scatter series with more points than this use ECharts large mode (no per-point hover styling). */
  LARGE_MODE_THRESHOLD: 2000,
  /** Line series with more points than this are down-sampled on screen (LTTB); data stays complete. */
  LTTB_THRESHOLD: 5000,
  /** Above this many rows a scatter is better read as a 2-D histogram / hexbin. */
  DENSITY_SUGGESTION: 50000,
  /** Facet panels at most. */
  MAX_FACETS: 12,
} as const;

/** Advice shown with a point chart of n rows (null when the chart draws every row comfortably). */
export function largeDataAdvice(n: number): string | null {
  if (n > LARGE_DATA.DENSITY_SUGGESTION) return `${n.toLocaleString("en")} rows: a seeded sample of ${LARGE_DATA.POINT_SAMPLE.toLocaleString("en")} is drawn; a 2-D histogram or hexbin shows all rows.`;
  if (n > LARGE_DATA.POINT_SAMPLE) return `${n.toLocaleString("en")} rows: a seeded sample of ${LARGE_DATA.POINT_SAMPLE.toLocaleString("en")} is drawn.`;
  return null;
}

type Series = Record<string, unknown> & { type?: string; data?: unknown[] };
/** Switch on large mode / LTTB sampling for big series (mutates and returns the option). */
export function applyLargeDataPolicy(option: EChartsOption): EChartsOption {
  const list = (Array.isArray(option.series) ? option.series : option.series ? [option.series] : []) as Series[];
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
