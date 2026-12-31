"use client";
import { useEffect, useRef } from "react";
import * as echarts from "echarts";

export function ChartView({ option }) {
  const element = useRef(null);
  useEffect(() => {
    const chart = echarts.init(element.current);
    chart.setOption(option);
    return () => chart.dispose();
  }, [option]);
  return <div ref={element} style={{ width: 640, height: 480 }} />;
}
