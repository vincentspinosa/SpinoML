/**
 * Minimal ECharts mount path for inspection charts only.
 */

import * as echarts from "echarts";
import type { ECharts } from "echarts";
import { toEchartsOption } from "./echarts-options";
import type { InspectionChart } from "./types";

export interface MountOptions {
  /** Prefer SVG when exporting vector (MET-17). Default canvas. */
  renderer?: "canvas" | "svg";
}

export function mountInspectionChart(
  el: HTMLElement,
  chart: InspectionChart,
  options: MountOptions = {},
): ECharts {
  const instance = echarts.init(el, undefined, {
    renderer: options.renderer ?? "canvas",
  });
  instance.setOption(toEchartsOption(chart));
  return instance;
}

export function disposeChart(instance: ECharts): void {
  instance.dispose();
}
