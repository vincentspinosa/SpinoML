/** The exported SVG shows the computed values: each data mark of a chart's SVG export, read back into data units, equals the chart's computed point. */
import * as echarts from "echarts";
import { computeChartAsync } from "../../../../src/charts/registry";
import { chartToSvg, DEFAULT_EXPORT, mmToPx, publicationStyle } from "../../../../src/charts/export";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { ColumnData } from "../../../../src/dataset/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { dataset, type Src } from "./charts.shared";
import { getRun, type Setup } from "./model.shared";

type AnyD = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
type Pts = Array<[number, number, number, number]>; // series, data index, x, y
const pts = (s: number, xs: number[], ys: Array<number | null>): Pts => xs.flatMap((x, i) => (ys[i] === null || ys[i] === undefined || !Number.isFinite(ys[i]!) ? [] : [[s, i, x, ys[i]!] as [number, number, number, number]]));

/** Points each chart draws as marks (scatter symbols, line symbols), from its computed data. */
const POINTS: Record<string, (d: AnyD) => Pts> = {
  scatter_trend: (d) => pts(0, d.x, d.y),
  line: (d) => d.series.flatMap((s: AnyD, k: number) => pts(k, d.x, s.y)),
  pred_vs_actual: (d) => pts(0, d.yTrue, d.predictions),
  residuals_vs_fitted: (d) => pts(0, d.predictions, d.residuals),
  cluster_scatter: (d) => d.clusters.flatMap((_: string, k: number) => { const p = d.points.filter((q: number[]) => q[2] === k); return pts(k, p.map((q: number[]) => q[0]), p.map((q: number[]) => q[1])); }),
};

function dcase(kind: string, name: string, ctx: (ex: EngineExports) => Promise<Record<string, unknown>>, req: { columns?: string[]; groupBy?: string; options?: Record<string, unknown> }, corpus?: string): AnnexCase {
  let inp: Record<string, unknown> = {};
  return {
    name: `${kind}: ${name}`, ...(corpus ? { corpus } : {}), tol: 1e-3,
    get input() { return inp; },
    spino: async (ex: EngineExports) => {
      const r = await computeChartAsync(kind, { exports: ex, ...(await ctx(ex)) } as never, { columns: req.columns ?? [], groupBy: req.groupBy ?? null, options: req.options ?? {} });
      const expected = POINTS[kind]!(r.data as AnyD);
      const svg = chartToSvg(r.option);
      // The axis mapping of each series, from ECharts itself on the same exported option and size.
      const inst = echarts.init(null, null, { renderer: "svg", ssr: true, width: mmToPx(DEFAULT_EXPORT.widthMm), height: mmToPx(DEFAULT_EXPORT.heightMm) });
      inst.setOption(publicationStyle(r.option, { fontSize: DEFAULT_EXPORT.fontSize }));
      const calibration: Record<string, number[]> = {};
      for (const s of new Set(expected.map((p) => p[0]))) {
        const mine = expected.filter((p) => p[0] === s);
        const xs = mine.map((p) => p[2]), ys = mine.map((p) => p[3]);
        const a = [Math.min(...xs), Math.min(...ys)], b = [Math.max(...xs) + (Math.max(...xs) === Math.min(...xs) ? 1 : 0), Math.max(...ys) + (Math.max(...ys) === Math.min(...ys) ? 1 : 0)];
        const pa = inst.convertToPixel({ seriesIndex: s }, a) as number[], pb = inst.convertToPixel({ seriesIndex: s }, b) as number[];
        calibration[String(s)] = [a[0]!, a[1]!, pa[0]!, pa[1]!, b[0]!, b[1]!, pb[0]!, pb[1]!];
      }
      inst.dispose();
      inp = { svg, expected, calibration };
      return expected.flatMap((p) => [p[2], p[3]]);
    },
  } as AnnexCase;
}
const D = (src: Src) => async () => ({ dataset: await dataset(src) });
const M = (s: Setup) => async (ex: EngineExports) => { const c = await getRun(ex, s); return { run: c.run, dataset: c.ds }; };
const RS = (corpus: string, algo: string, target: string, rows?: number, features?: string[]): Setup => ({ src: { corpus, ...(rows ? { rows } : {}) }, algo, target, protocol: { kind: "holdout", test: 0.3, seed: 1 }, params: {}, ...(features ? { features } : {}) });

function fuzzCase(r: () => number, i: number): AnnexCase {
  const n = 5 + Math.floor(r() * 60);
  const scale = 10 ** Math.floor(r() * 8 - 4);
  const x = Array.from({ length: n }, () => (r() - 0.5) * scale * 10);
  const y = Array.from({ length: n }, (_, k) => (r() < 0.1 ? null : x[k]! * (r() - 0.3) + r() * scale));
  const kind = i % 2 ? "scatter_trend" : "line";
  return dcase(kind, `fuzz ${i}: ${n} rows, scale ${scale}`, async () => {
    const col = (id: string, v: Array<number | null>): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v.map((q) => q ?? 0), valid: v.map((q) => q !== null) });
    return { dataset: await createDataset({ id: `f${i}`, rowCount: n, columns: [col("x", x), col("y", y)] }) };
  }, kind === "scatter_trend" ? { columns: ["x", "y"] } : { columns: ["y"], options: { xColumn: "x" } });
}

annexSuite({
  url: import.meta.url,
  component: "display",
  script: "visualization/display_readback.py",
  tol: 1e-3,
  items: {
    svg_values: {
      cases: () => [
        dcase("scatter_trend", "iris sepal length × width", D({ corpus: "iris" }), { columns: ["sepal_length_cm", "sepal_width_cm"] }, "iris"),
        dcase("scatter_trend", "wine alcohol × proline", D({ corpus: "wine" }), { columns: ["alcohol", "proline"] }, "wine"),
        dcase("scatter_trend", "breast cancer radius × texture with OLS", D({ corpus: "breast_cancer", rows: 180 }), { columns: ["mean_radius", "mean_texture"], options: { trend: "ols" } }, "breast_cancer"),
        dcase("line", "iris two series in row order", D({ corpus: "iris" }), { columns: ["sepal_length_cm", "petal_length_cm"] }, "iris"),
        dcase("line", "reg_small over x1, missing cells", D({ corpus: "reg_small", miss: 4 }), { columns: ["y", "x2"], options: { xColumn: "x1" } }, "reg_small"),
        dcase("pred_vs_actual", "linear regression on diabetes", M(RS("diabetes", "linear_regression", "target")), {}, "diabetes"),
        dcase("residuals_vs_fitted", "ridge on reg_medium", M(RS("reg_medium", "ridge", "y", 300)), {}, "reg_medium"),
        dcase("scatter_trend", "diabetes bmi × blood pressure (first 150 rows)", D({ corpus: "diabetes", rows: 150 }), { columns: ["bmi", "bp"] }, "diabetes"),
        dcase("line", "wine proline in row order", D({ corpus: "wine" }), { columns: ["proline"] }, "wine"),
        dcase("residuals_vs_fitted", "random forest on iris petal width", M(RS("iris", "random_forest_regressor", "petal_width_cm", undefined, ["sepal_length_cm", "petal_length_cm"])), {}, "iris"),
        dcase("line", "edge magnitudes (1e300)", D({ corpus: "edge_magnitudes" }), { columns: ["huge"] }, "edge_magnitudes"),
        dcase("cluster_scatter", "k-means on clusters", M({ src: { corpus: "clusters", rows: 200 }, algo: "kmeans", protocol: { kind: "none" }, params: { nClusters: 4 }, features: ["x1", "x2"] }), { columns: ["x1", "x2"] }, "clusters"),
      ],
      edge: () => [dcase("scatter_trend", "a single point", D({ corpus: "reg_small", rows: 1 }), { columns: ["x1", "y"] }), dcase("scatter_trend", "constant x", D({ corpus: "edge_constant" }), { columns: ["const", "y"] })],
      fuzz: { seed: 91, count: 20, make: fuzzCase },
    },
  },
});
