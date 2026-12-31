"use client";
import { useEffect, useRef } from "react";
import * as echarts from "echarts";

export function ChartView({ option }) {
  const element = useRef(null);
  useEffect(() => {
    const chart = echarts.init(element.current);
    chart.setOption(option);
    // The values under the pointer, with 3 decimals.
    chart.setOption({
      tooltip: { valueFormatter: (value) => value.toFixed(3) },
    });
    return () => chart.dispose();
  }, [option]);
  return <div ref={element} style={{ width: 640, height: 420 }} />;
}
