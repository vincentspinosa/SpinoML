/** Data charts vs statsmodels / NumPy / SciPy / pandas. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as echarts from "echarts";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import { computeChart, listCharts } from "../../../../src/charts/registry";
import "../../../../src/charts/specs";
import { setPaletteFromCssText } from "../../../../src/styles/palette";
import { lowess, olsLine } from "../../../../src/engine/chart-stats-api";
import { pyRef, py } from "../../py-ref";
import { recordNear } from "../../validation-record";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const r = rng(8);
const g = () => r() + r() + r() + r() - 2;
const N = 150;
const X = Array.from({ length: N }, () => Math.round(g() * 300) / 100); // ties
const Y = X.map((x) => Math.sin(x) * 2 + g() * 0.6 + (r() < 0.05 ? 6 : 0));
const W = Array.from({ length: N }, () => r() * 10);
const C = X.map(() => ["red", "green", "blue"][Math.floor(r() * 3)]!);
const D = X.map(() => ["s", "m", "l", "xl"][Math.floor(r() * 4)]!);
const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};
const fcol = (id: string, v: Array<number | null>): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v.map((x) => x ?? 0), valid: v.map((x) => x !== null) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("data charts", () => {
  let ex: EngineExports;
  let ds: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
    ds = await createDataset({ id: "d", rowCount: N, columns: [fcol("x", X), fcol("y", Y), fcol("w", W.map((v, i) => (i % 17 === 0 ? null : v))), scol("c", C), scol("d", D)] });
  });

  it("kernels = statsmodels lowess, numpy polyfit", () => {
    const e = pyRef<Record<string, number[]>>(py("visualization/charts-data/01.py"), { x: X, y: Y });
    near(lowess(ex, X, Y).fit, e.lw!, 1e-10, "lowess");
    near(lowess(ex, X, Y, 0.2, 0).fit, e.lw2!, 1e-10, "lowess frac 0.2 it 0");
    const l = olsLine(ex, X, Y);
    near([l.intercept, l.slope], e.ols!, 1e-10, "ols");
  });

  it("chart data = pandas crosstab / numpy percentiles", () => {
    const cross = computeChart("grouped_bars", { exports: ex, dataset: ds }, { columns: ["c"], groupBy: "d" }).data as { rows: string[]; cols: string[]; counts: number[][] };
    const box = computeChart("box_grouped", { exports: ex, dataset: ds }, { columns: ["y"], groupBy: "c" }).data as { groups: string[]; boxes: Array<{ q1: number; q2: number; q3: number }> };
    const e = pyRef<{ ct: number[][]; q: number[][] }>(py("visualization/charts-data/02.py"), { c: C, d: D, y: Y, rows: cross.rows, cols: cross.cols, groups: box.groups });
    expect(cross.counts).toEqual(e.ct);
    box.boxes.forEach((b, i) => near([b.q1, b.q2, b.q3], e.q[i]!, 1e-12, `box ${i}`));
    const sc = computeChart("scatter_trend", { exports: ex, dataset: ds }, { columns: ["x", "y"], options: { colorBy: "c", sizeBy: "w", trend: "lowess" } }).data as { x: number[]; trend: { kind: string } };
    expect(sc.x.length).toBe(N - Math.ceil(N / 17)); // rows with a missing size are left out
    expect(sc.trend.kind).toBe("lowess");
  });

  it("every data chart renders to SVG", () => {
    const req: Record<string, { columns?: string[]; groupBy?: string; options?: Record<string, unknown> }> = {
      line: { columns: ["x", "y"], options: { xColumn: "w" } }, box_grouped: { columns: ["y"], groupBy: "d" },
      scatter_trend: { columns: ["x", "y"], options: { colorBy: "w", trend: "ols" } }, grouped_bars: { columns: ["c"], groupBy: "d", options: { mode: "percent" } },
    };
    for (const [kind, q] of Object.entries(req)) {
      const o = computeChart(kind, { exports: ex, dataset: ds }, q).option;
      const c = echarts.init(null, null, { renderer: "svg", ssr: true, width: 700, height: 500 });
      c.setOption(o as echarts.EChartsOption);
      expect(c.renderToSVGString(), kind).toMatch(/^<svg/);
      c.dispose();
    }
    expect(listCharts("data").length).toBe(9);
  });
});
