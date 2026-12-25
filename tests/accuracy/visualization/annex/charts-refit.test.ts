/** Refit charts of engines plan 8.3 (part 2c) vs scikit-learn, and rendering. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as echarts from "echarts";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import type { RoleMap } from "../../../../src/workspace/roles";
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

describe("refit charts (8.3 part 2c)", () => {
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

  it("learning curve, validation curve, lasso path, partial dependence = sklearn", async () => {
    const predefined = { kind: "predefined", splits: splits.map((s) => ({ train: s.train.map((i) => ds.rowIds[i]!), test: s.test.map((i) => ds.rowIds[i]!) })) } as ExperimentConfig["protocol"];
    const lin = await exp(regRoles, { algorithmId: "linear_regression", protocol: predefined });
    const lc = (await computeChartAsync("learning_curve", { exports: ex, ...lin }, {})).data as { lines: Array<{ x: number; test: { mean: number } }> };
    const ridge = await exp(regRoles, { algorithmId: "ridge", params: { alphaSelection: "fixed", alpha: 1 }, protocol: predefined });
    const vc = (await computeChartAsync("validation_curve", { exports: ex, ...ridge }, { options: { param: "alpha", values: "0.01, 1, 100, 10000" } })).data as { lines: Array<{ test: { mean: number }; train: { mean: number } | null }> };
    const lasso = await exp(regRoles, { algorithmId: "lasso", params: { alphaSelection: "fixed", alpha: 0.1 }, protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const rp = (await computeChartAsync("regularization_path", { exports: ex, ...lasso }, { options: { points: 6, decades: 3 } })).data as { grid: number[]; features: string[]; coef: number[][] };
    const full = await exp(regRoles, { algorithmId: "linear_regression", protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const pd = (await computeChartAsync("pdp_ice", { exports: ex, dataset: ds, run: full.run }, { columns: ["a"], options: { gridResolution: 20 } })).data as { grid: number[]; average: number[] };
    const pdc = (await computeChartAsync("pdp_ice", { exports: ex, dataset: ds, run: full.run }, { columns: ["c"] })).data as { grid: number[]; average: number[] };
    const logit = await exp(clfRoles, { algorithmId: "logistic_regression", params: { tol: 1e-12, maxIter: 10000 }, protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const pl = (await computeChartAsync("pdp_ice", { exports: ex, dataset: ds, run: logit.run }, { columns: ["b"], options: { gridResolution: 15, iceLines: 5 } })).data as { grid: number[]; average: number[] };
    const e = pyRef<Record<string, number[]>>(py("visualization/charts-refit/01.py"), { X: A.map((a, i) => [a, B[i]!, C[i]!]), y: YR, yb: YB, splits, grid: rp.grid });
    expect(lc.lines.map((l) => l.x)).toEqual(e.lc_sizes);
    near(lc.lines.map((l) => l.test.mean), e.lc_test!, 1e-9, "learning curve");
    near(vc.lines.map((l) => l.test.mean), e.vc_test!, 1e-8, "validation curve test");
    if (vc.lines[0]!.train) near(vc.lines.map((l) => l.train!.mean), e.vc_train!, 1e-8, "validation curve train");
    (e.path as unknown as number[][]).forEach((row, gi) => near(rp.features.map((_, j) => rp.coef[j]![gi]!), row, 1e-5, `lasso path ${gi}`));
    near(pd.grid, e.pd_grid!, 1e-12, "pd grid");
    near(pd.average, e.pd_avg!, 1e-9, "pd average");
    near(pdc.grid, e.pdc_grid!, 0, "pd grid (distinct values)");
    near(pdc.average, e.pdc_avg!, 1e-9, "pd average (distinct values)");
    near(pl.grid, e.pl_grid!, 1e-12, "classifier pd grid");
    near(pl.average, e.pl_avg!, 1e-5, "classifier pd average");
  }, 170000);

  it("boosting curve, elbow, dendrogram; every refit chart renders", async () => {
    const gb = await exp(regRoles, { algorithmId: "gradient_boosting_regressor", params: { nEstimators: 40 }, protocol: { kind: "holdout", test: 0.25, seed: 3 } as ExperimentConfig["protocol"] });
    const st = (await computeChartAsync("staged_curve", { exports: ex, dataset: ds, ...gb }, {})) as { data: { sets: Array<{ name: string; values: number[] }> }; option: unknown };
    const held = st.data.sets.find((s) => s.name !== "train")!;
    expect(held.values.length).toBe(40);
    const t = gb.run.splits[0]!.evals.find((x) => x.name !== "train")!;
    const e = pyRef<{ mse: number }>(py("visualization/charts-refit/02.py"), { y: t.yTrue, p: t.predictions });
    near([held.values[39]!], [e.mse], 1e-10, "last stage = the run's held-out MSE");
    const gbc = await exp(clfRoles, { algorithmId: "gradient_boosting_classifier", params: { nEstimators: 20 }, protocol: { kind: "holdout", test: 0.25, seed: 3 } as ExperimentConfig["protocol"] });
    const stc = (await computeChartAsync("staged_curve", { exports: ex, dataset: ds, ...gbc }, {})).data as { sets: Array<{ name: string; values: number[] }> };
    const tc = gbc.run.splits[0]!.evals.find((x) => x.name !== "train")!;
    const acc = tc.yTrue.filter((y, i) => y === tc.predictions[i]).length / tc.yTrue.length;
    near([stc.sets.find((s) => s.name !== "train")!.values[19]!], [acc], 1e-12, "last stage = the run's held-out accuracy");
    const km = await exp(unsRoles, { algorithmId: "kmeans", params: { nClusters: 3 }, protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const el = await computeChartAsync("elbow", { exports: ex, ...km }, { options: { kMax: 6 } });
    const inertia = (el.data as { series: Array<{ values: number[] }> }).series[0]!.values;
    near([inertia[2]!], [(km.run.final.introspection as { inertia: number }).inertia], 1e-12, "elbow at the run's k");
    expect(svg(el.option)).toMatch(/^<svg/);
    const gm = await exp(unsRoles, { algorithmId: "gaussian_mixture", protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    expect(svg((await computeChartAsync("elbow", { exports: ex, ...gm }, { options: { kMax: 4 } })).option)).toMatch(/^<svg/);
    const ag = await exp(unsRoles, { algorithmId: "agglomerative", params: { nClusters: 3 }, protocol: { kind: "none" } as ExperimentConfig["protocol"] });
    const dg = computeChart("model_dendrogram", { exports: ex, run: ag.run }, {});
    const dd = dg.data as { segments: number[][]; cut: number; nLeaves: number };
    expect(dd.nLeaves).toBe(N);
    expect(dd.segments.length).toBeGreaterThan(N - 2);
    const dist = sortDesc((ag.run.final.state as { distances: number[] }).distances);
    expect(dd.cut).toBeLessThan(dist[1]!);
    expect(dd.cut).toBeGreaterThan(dist[2]!);
    expect(svg(dg.option)).toMatch(/^<svg/);
    expect(svg(st.option)).toMatch(/^<svg/);
    const lin = await exp(clfRoles, { algorithmId: "logistic_regression", protocol: { kind: "stratified_kfold", nFolds: 3, seed: 1 } as ExperimentConfig["protocol"] });
    for (const [kind, req] of [["learning_curve", {}], ["validation_curve", { options: { param: "C" } }], ["validation_curve", { options: { param: "penalty", values: "l2, none" } }], ["regularization_path", {}], ["pdp_ice", { columns: ["c"], options: { centered: true } }]] as const) {
      const o = await computeChartAsync(kind, { exports: ex, dataset: ds, ...lin }, req as never);
      expect(svg(o.option), kind).toMatch(/^<svg/);
    }
    expect(() => computeChart("learning_curve", { exports: ex, dataset: ds, ...lin }, {})).toThrow(/computeChartAsync/);
    await expect(computeChartAsync("staged_curve", { exports: ex, dataset: ds, ...lin }, {})).rejects.toThrow(/gradient boosting/);
  }, 170000);
});
function sortDesc(v: number[]): number[] {
  return [...v].sort((a, b) => b - a);
}
