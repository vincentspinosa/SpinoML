/** Refit charts vs scikit-learn, and rendering. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as echarts from "echarts";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import type { RoleMap } from "../../../../src/dataset/roles";
import { runExperiment, type ExperimentConfig, type ExperimentInput } from "../../../../src/evaluation/protocol";
import { computeChart, computeChartAsync } from "../../../../src/charts/registry";
import "../../../../src/charts/specs";
import { setPaletteFromCssText } from "../../../../src/styles/palette";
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
const r = rng(5);
const g = () => r() + r() + r() + r() - 2;
const N = 120;
const A = Array.from({ length: N }, () => g() * 2);
const B = Array.from({ length: N }, () => g() * 2);
const C = Array.from({ length: N }, () => Math.round(g() * 3));
const YR = A.map((a, i) => 1 + 2 * a - B[i]! + 0.5 * C[i]! + g());
const YB = A.map((a, i) => (a - B[i]! + g() * 2 > 0 ? "yes" : "no"));
const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)].sort() }, values: v, valid: v.map(() => true) });
const near0 = (a: Array<number | null>, b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v! - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};
const svg = (o: unknown) => {
  const c = echarts.init(null, null, { renderer: "svg", ssr: true, width: 700, height: 500 });
  c.setOption(o as echarts.EChartsOption);
  const s = c.renderToSVGString();
  c.dispose();
  return s;
};

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("charts that fit the model again", () => {
  let ex: EngineExports;
  let ds: CanonicalDataset;
  const folds = Array.from({ length: 5 }, (_, f) => ({ test: Array.from({ length: N }, (_, i) => i).filter((i) => i % 5 === f) }));
  const splits = folds.map((f) => ({ train: Array.from({ length: N }, (_, i) => i).filter((i) => !f.test.includes(i)), test: f.test }));
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
    ds = await createDataset({ id: "f", rowCount: N, columns: [fcol("a", A), fcol("b", B), fcol("c", C), fcol("yr", YR), scol("yb", YB)] });
  });
  const regRoles: RoleMap = { a: "feature", b: "feature", c: "feature", yr: "target", yb: "exclude" };
  const clfRoles: RoleMap = { a: "feature", b: "feature", c: "feature", yr: "exclude", yb: "target" };
  const unsRoles: RoleMap = { a: "feature", b: "feature", c: "feature", yr: "exclude", yb: "exclude" };
  const exp = async (roles: RoleMap, config: ExperimentConfig) => {
    const input: ExperimentInput = { dataset: ds, roles };
    return { run: await runExperiment(ex, input, config), experiment: { input, config } };
  };

  it("learning curve, partial dependence = sklearn", async () => {
    const predefined = { kind: "predefined", splits: splits.map((s) => ({ train: s.train.map((i) => ds.rowIds[i]!), test: s.test.map((i) => ds.rowIds[i]!) })) } as ExperimentConfig["protocol"];
    const lin = await exp(regRoles, { algorithmId: "linear_regression", protocol: predefined });
    const lc = (await computeChartAsync("learning_curve", { exports: ex, ...lin }, {})).data as { lines: Array<{ x: number; test: { mean: number } }> };
    const full = await exp(regRoles, { algorithmId: "linear_regression", protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const pd = (await computeChartAsync("pdp_ice", { exports: ex, dataset: ds, run: full.run }, { columns: ["a"], options: { gridResolution: 20 } })).data as { grid: number[]; average: number[] };
    const pdc = (await computeChartAsync("pdp_ice", { exports: ex, dataset: ds, run: full.run }, { columns: ["c"] })).data as { grid: number[]; average: number[] };
    const logit = await exp(clfRoles, { algorithmId: "logistic_regression", params: { tol: 1e-12, maxIter: 10000 }, protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const pl = (await computeChartAsync("pdp_ice", { exports: ex, dataset: ds, run: logit.run }, { columns: ["b"], options: { gridResolution: 15, iceLines: 5 } })).data as { grid: number[]; average: number[] };
    const e = pyRef<Record<string, number[]>>(py("visualization/charts-refit/01.py"), { X: A.map((a, i) => [a, B[i]!, C[i]!]), y: YR, yb: YB, splits });
    expect(lc.lines.map((l) => l.x)).toEqual(e.lc_sizes);
    near(lc.lines.map((l) => l.test.mean), e.lc_test!, 1e-9, "learning curve");
    near(pd.grid, e.pd_grid!, 1e-12, "pd grid");
    near(pd.average, e.pd_avg!, 1e-9, "pd average");
    near(pdc.grid, e.pdc_grid!, 0, "pd grid (distinct values)");
    near(pdc.average, e.pdc_avg!, 1e-9, "pd average (distinct values)");
    near(pl.grid, e.pl_grid!, 1e-12, "classifier pd grid");
    near(pl.average, e.pl_avg!, 1e-5, "classifier pd average");
  }, 170000);

  it("elbow; every refit chart renders", async () => {
    const km = await exp(unsRoles, { algorithmId: "kmeans", params: { nClusters: 3 }, protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const el = await computeChartAsync("elbow", { exports: ex, ...km }, { options: { kMax: 6 } });
    const inertia = (el.data as { series: Array<{ values: number[] }> }).series[0]!.values;
    near([inertia[2]!], [(km.run.final.introspection as { inertia: number }).inertia], 1e-12, "elbow at the run's k");
    expect(svg(el.option)).toMatch(/^<svg/);
    const lin = await exp(clfRoles, { algorithmId: "logistic_regression", protocol: { kind: "stratified_kfold", nFolds: 3, seed: 1 } as ExperimentConfig["protocol"] });
    for (const [kind, req] of [["learning_curve", {}], ["pdp_ice", { columns: ["c"], options: { centered: true } }]] as const) {
      const o = await computeChartAsync(kind, { exports: ex, dataset: ds, ...lin }, req as never);
      expect(svg(o.option), kind).toMatch(/^<svg/);
    }
    expect(() => computeChart("learning_curve", { exports: ex, dataset: ds, ...lin }, {})).toThrow(/computeChartAsync/);
  }, 170000);
});
