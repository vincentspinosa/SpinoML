/** Model charts vs scikit-learn / statsmodels, and rendering from real runs. */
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
import { runExperiment, type ExperimentResult } from "../../../../src/evaluation/protocol";
import { computeChart } from "../../../../src/charts/registry";
import "../../../../src/charts/specs";
import { setPaletteFromCssText } from "../../../../src/styles/palette";
import { calibrationCurve, prCurve, rocCurve, silhouetteSamples } from "../../../../src/engine/chart-stats-api";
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
const r = rng(21);
const g = () => r() + r() + r() + r() - 2;
const N = 160;
const A = Array.from({ length: N }, () => g() * 2);
const B = Array.from({ length: N }, () => g() * 2);
const Cc = Array.from({ length: N }, () => g());
const YR = A.map((a, i) => 1 + 2 * a - B[i]! + g() * 0.8 + (i === 7 ? 9 : 0));
const YB = A.map((a, i) => (a + B[i]! + g() * 1.5 > 0 ? "yes" : "no"));
const YM = A.map((a, i) => (a > 0.8 ? "hi" : a + B[i]! < -0.5 ? "lo" : "mid"));
const y01 = A.map((a) => (a + g() > 0 ? 1 : 0));
const score = A.map((a, i) => Math.round((a + B[i]! * 0.3) * 4) / 4); // ties
const prob = score.map((s) => 1 / (1 + Math.exp(-s)));
const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => {
    if (b[i] === null || !Number.isFinite(b[i]!)) expect(Number.isFinite(v), `${msg}[${i}]`).toBe(false);
    else expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!)));
  });
};
const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)].sort() }, values: v, valid: v.map(() => true) });

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("model charts", () => {
  let ex: EngineExports;
  let ds: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
    ds = await createDataset({ id: "m", rowCount: N, columns: [fcol("a", A), fcol("b", B), fcol("c", Cc), fcol("yr", YR), scol("yb", YB), scol("ym", YM)] });
  });

  it("kernels = sklearn roc_curve / precision_recall_curve / calibration_curve / silhouette_samples", () => {
    const X = A.map((a, i) => [a, B[i]!, Cc[i]!]);
    const lab = A.map((a, i) => (i % 23 === 0 ? -1 : a > 0.7 ? 2 : a + B[i]! > 0 ? 1 : 0));
    const e = pyRef<Record<string, Array<number | null>>>(py("visualization/charts-model/01.py"), { y: y01, s: score, p: prob, X, lab });
    const roc = rocCurve(ex, y01, score);
    near(roc.fpr, e.fpr as number[], 1e-12, "fpr");
    near(roc.tpr, e.tpr as number[], 1e-12, "tpr");
    expect(roc.thresholds[0]).toBe(Infinity);
    near(roc.thresholds.slice(1), (e.rth as number[]).slice(1), 1e-12, "roc thresholds");
    near([roc.auc], e.auc as number[], 1e-12, "auc");
    const prc = prCurve(ex, y01, score);
    near(prc.precision, e.p as number[], 1e-12, "precision");
    near(prc.recall, e.r as number[], 1e-12, "recall");
    near(prc.thresholds, e.pth as number[], 1e-12, "pr thresholds");
    near([prc.averagePrecision], e.ap as number[], 1e-12, "AP");
    for (const st of ["uniform", "quantile"] as const) {
      const c = calibrationCurve(ex, y01, prob, 7, st);
      near(c.probTrue, e[`ct_${st}`] as number[], 1e-12, `calibration true ${st}`);
      near(c.probPred, e[`cp_${st}`] as number[], 1e-12, `calibration pred ${st}`);
    }
    near(silhouetteSamples(ex, X.flat(), lab, 3, 3), e.sil as number[], 1e-9, "silhouette");
  });

  it("every model chart renders from real runs; wrong-task charts explain why", async () => {
    const run = (algorithmId: string, roles: RoleMap, protocol: Record<string, unknown>, extra: Record<string, unknown> = {}) => runExperiment(ex, { dataset: ds, roles }, { algorithmId, protocol: protocol as never, ...extra } as never);
    const feat = { a: "feature", b: "feature", c: "feature" } as const;
    const ex0 = { yr: "exclude", yb: "exclude", ym: "exclude" } as const;
    const reg = await run("linear_regression", { ...feat, ...ex0, yr: "target" }, { kind: "holdout", test: 0.25, seed: 1 });
    const bin = await run("logistic_regression", { ...feat, ...ex0, yb: "target" }, { kind: "stratified_kfold", nFolds: 4, seed: 1 }, { permutationImportance: { nRepeats: 2 } });
    const multi = await run("logistic_regression", { ...feat, ...ex0, ym: "target" }, { kind: "holdout", test: 0.3, seed: 2 });
    const km = await run("kmeans", { ...feat, ...ex0 }, { kind: "none" }, { params: { nClusters: 3 } });
    const iso = await run("isolation_forest", { ...feat, ...ex0 }, { kind: "none" });
    const mlp = await run("mlp", { ...feat, ...ex0, yr: "target" }, { kind: "holdout", test: 0.25, seed: 1 });
    expect(km.final.diagnostics?.silhouette?.values.length).toBe(N);
    const cases: Array<[string, ExperimentResult, Record<string, unknown>?, string[]?]> = [
      ["pred_vs_actual", reg], ["residuals_vs_fitted", reg], ["coefficients", reg], ["importances", reg],
      ["confusion", bin, { normalize: "true" }], ["roc", bin], ["pr", bin], ["reliability", bin], ["threshold", bin], ["importances", bin], ["coefficients", bin],
      ["confusion", multi], ["roc", multi], ["pr", multi], ["reliability", multi, { strategy: "quantile" }], ["coefficients", multi, { class: "lo" }],
      ["cluster_scatter", km, {}, ["a", "b"]], ["silhouette", km], ["anomaly_scores", iso], ["loss_curve", mlp],
    ];
    for (const [kind, rr, options, columns] of cases) {
      const o = computeChart(kind, { exports: ex, dataset: ds, run: rr }, { ...(columns ? { columns } : {}), ...(options ? { options } : {}) }).option;
      const c = echarts.init(null, null, { renderer: "svg", ssr: true, width: 700, height: 520 });
      c.setOption(o as echarts.EChartsOption);
      expect(c.renderToSVGString(), `${kind} ${rr.algorithmId}`).toMatch(/^<svg/);
      c.dispose();
    }
    expect(() => computeChart("roc", { exports: ex, dataset: ds, run: reg }, {})).toThrow(/binary \/ multiclass/);
    expect(() => computeChart("threshold", { exports: ex, dataset: ds, run: multi }, {})).toThrow(/binary/);
    // ROC from the run = sklearn on the out-of-fold probabilities
    const rd = computeChart("roc", { exports: ex, dataset: ds, run: bin }, {}).data as { set: string; curves: Array<{ curve: { auc: number } }> };
    expect(rd.set).toBe("out-of-fold");
    const k = bin.labels!.length;
    const e = pyRef<{ auc: number }>(py("visualization/charts-model/02.py"), { y: bin.oof!.yTrue, p: bin.oof!.yTrue.map((_, i) => bin.oof!.proba![i * k + 1]!) });
    near([rd.curves[0]!.curve.auc], [e.auc], 1e-12, "run auc");
  }, 120000);
});
