/** Server-side rendering of report charts to SVG strings (ECharts SSR, no DOM needed). */
import * as echarts from "echarts";
import type { ReportChart } from "./charts";

export function renderChartSvg(c: ReportChart): string {
  const chart = echarts.init(null, null, { renderer: "svg", ssr: true, width: c.width, height: c.height });
  try {
    chart.setOption(c.option as echarts.EChartsOption);
    return chart.renderToSVGString();
  } finally {
    chart.dispose();
  }
}
