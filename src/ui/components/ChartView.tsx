/** Mounts an ECharts option (rebuilt pages). Falls back to a notice where no canvas exists (tests, old browsers). */
import { digits } from "../store/display";
import { useEffect, useRef, useState } from "preact/hooks";
import * as echarts from "echarts";
import type { EChartsOption } from "echarts";
import { t } from "../../i18n/translate";

export function ChartView({ option, label, heightRem = 20, testId, onPick }: { option: EChartsOption; label: string; heightRem?: number; testId?: string; onPick?: ((p: { seriesIndex: number; dataIndex: number }) => void) | undefined }) {
  const ref = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let chart: echarts.ECharts | null = null;
    let ro: ResizeObserver | null = null;
    if (!canvasWorks()) {
      setFailed(true);
      return;
    }
    try {
      chart = echarts.init(el, undefined, { renderer: "canvas" });
      chart.setOption(withReadableAxes(option));
      if (onPick) chart.on("click", (p) => onPick({ seriesIndex: (p as { seriesIndex?: number }).seriesIndex ?? 0, dataIndex: (p as { dataIndex?: number }).dataIndex ?? 0 }));
      if (typeof ResizeObserver !== "undefined") {
        ro = new ResizeObserver(() => chart?.resize());
        ro.observe(el);
      }
    } catch {
      setFailed(true);
    }
    return () => {
      ro?.disconnect();
      chart?.dispose();
    };
  }, [option]);
  return (
    <figure class="chart-view" data-testid={testId}>
      <div ref={ref} role="img" aria-label={label} style={{ height: `${heightRem}rem` }} />
      {failed ? <p class="hint">{t("chart.unavailable")}</p> : null}
      <figcaption class="hint">{label}</figcaption>
    </figure>
  );
}

let canvasOk: boolean | null = null;

/** A 2D canvas is available (not in test DOMs or some locked-down browsers): checked once. */
function canvasWorks(): boolean {
  if (canvasOk !== null) return canvasOk;
  try {
    const orig = console.error;
    console.error = () => undefined; // jsdom reports "not implemented" here
    try {
      canvasOk = !!document.createElement("canvas").getContext("2d");
    } finally {
      console.error = orig;
    }
  } catch {
    canvasOk = false;
  }
  return canvasOk;
}

/** Value axes show at most 6 significant digits (bounds taken from the data would print 17). */
function withReadableAxes(option: EChartsOption): EChartsOption {
  const fix = (axis: unknown): unknown => {
    if (Array.isArray(axis)) return axis.map(fix);
    if (!axis || typeof axis !== "object") return axis;
    const a = axis as { type?: string; axisLabel?: { formatter?: unknown } };
    if (a.type !== "value" || a.axisLabel?.formatter) return axis;
    return { ...a, axisLabel: { ...(a.axisLabel ?? {}), formatter: (v: number) => (Number.isFinite(v) ? String(Number(v.toPrecision(digits()))) : String(v)) } };
  };
  const o = option as { xAxis?: unknown; yAxis?: unknown };
  return { ...option, ...(o.xAxis ? { xAxis: fix(o.xAxis) } : {}), ...(o.yAxis ? { yAxis: fix(o.yAxis) } : {}) } as EChartsOption;
}
