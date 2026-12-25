/** Metric registry and report builder (engines plan 7.1) vs scikit-learn / SciPy / statsmodels. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { evaluateMetrics, type MetricReport } from "../../../../src/metrics/evaluate";
import { metricsFor, type MetricInput } from "../../../../src/metrics/registry";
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
const r = rng(23);
const N = 150;
// binary
const s1 = Array.from({ length: N }, () => r());
const yb = s1.map((p) => (r() < 0.15 + 0.7 * p ? 1 : 0));
const pb = s1.map((p) => (p >= 0.5 ? 1 : 0));
const probaB = s1.flatMap((p) => [1 - p, p]);
// multiclass (4 classes)
const K = 4;
const probaM: number[] = [];
const ym: number[] = [];
const pm: number[] = [];
for (let i = 0; i < N; i++) {
  const w = Array.from({ length: K }, () => r() + 0.05);
  const t = w.reduce((a, b) => a + b, 0);
  const p = w.map((v) => v / t);
  probaM.push(...p);
  const u = r();
  let c = 0;
  let acc = p[0]!;
  while (u > acc && c < K - 1) acc += p[++c]!;
  ym.push(r() < 0.6 ? c : Math.floor(r() * K));
  pm.push(p.indexOf(Math.max(...p)));
}
// regression (positive values for deviances)
const yr = Array.from({ length: N }, () => 0.5 + r() * 4);
const pr = yr.map((v) => Math.max(0.05, v + (r() - 0.5) * 1.5));
const lo = pr.map((v) => v - 0.6);
const hi = pr.map((v) => v + 0.6);

const val = (rep: MetricReport, id: string) => rep.metrics.find((m) => m.id === id)?.value;

describe("metric registry", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  const check = (rep: MetricReport, e: Record<string, number>, tol = 1e-12) => {
    for (const [id, v] of Object.entries(e)) {
      const got = val(rep, id);
      recordNear(import.meta.url, id, got ?? null, v, tol);
      expect(got, id).not.toBeNull();
      expect(Math.abs(got! - v), `${id}: ${got} vs ${v}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(v)));
    }
  };

  it("binary: every metric = sklearn; Wilson CI = statsmodels; thresholds = roc / PR curves", () => {
    const rep = evaluateMetrics(ex, { task: "binary", yTrue: yb, yPred: pb, proba: probaB, k: 2 }, { ci: { nResamples: 200, seed: 3n } });
    const e = pyRef<Record<string, number> & { wilson: number[]; youden: number; f1t: number; report: number[][] }>(py("predictions/metrics-registry/01.py"), { y: yb, p: pb, s: s1 });
    const { wilson, youden, f1t, report, ...scalars } = e;
    check(rep, scalars);
    const acc = rep.metrics.find((m) => m.id === "accuracy")!;
    expect(acc.ci!.method).toBe("wilson");
    expect(Math.abs(acc.ci!.low - wilson[0]!)).toBeLessThan(1e-12);
    expect(Math.abs(acc.ci!.high - wilson[1]!)).toBeLessThan(1e-12);
    const auc = rep.metrics.find((m) => m.id === "roc_auc")!;
    expect(auc.ci!.method).toBe("bootstrap");
    expect(auc.ci!.low).toBeLessThan(auc.value!);
    expect(auc.ci!.high).toBeGreaterThan(auc.value!);
    const th = rep.details.thresholds as { youden: { threshold: number }; f1: { threshold: number } };
    expect(th.youden.threshold).toBe(youden);
    expect(th.f1.threshold).toBe(f1t);
    const cr = rep.details.classReport as { precision: number[]; recall: number[]; f1: number[]; support: number[] };
    expect([cr.precision, cr.recall, cr.f1, cr.support].flat().map((v) => +v.toFixed(12))).toEqual(report.flat().map((v) => +v.toFixed(12)));
    // without probabilities: probability metrics are not offered
    const ids = metricsFor({ task: "binary", yTrue: yb, yPred: pb }).map((m) => m.id);
    expect(ids).not.toContain("log_loss");
    expect(ids).toContain("mcc");
  });

  it("multiclass: averages, MCC, κ, top-k, one-vs-rest / one-vs-one AUC, AP, ECE", () => {
    const rep = evaluateMetrics(ex, { task: "multiclass", yTrue: ym, yPred: pm, proba: probaM, k: K }, { ci: false });
    const e = pyRef<Record<string, number>>(py("predictions/metrics-registry/02.py"), { y: ym, p: pm, P: probaM });
    check(rep, e, 1e-12);
  });

  it("regression: deviances, pinball, D², RMSLE, WAPE, correlations, interval coverage; residual diagnostics", () => {
    const rep = evaluateMetrics(ex, { task: "regression", yTrue: yr, yPred: pr, lower: lo, upper: hi, nModelFeatures: 3 }, { ci: { nResamples: 30 }, params: { pinball_loss: { alpha: 0.9 }, d2_pinball: { alpha: 0.25 }, tweedie_deviance: { power: 1.5 }, d2_tweedie: { power: 2 } } });
    const e = pyRef<Record<string, number>>(py("predictions/metrics-registry/03.py"), { y: yr, p: pr, lo, hi });
    check(rep, e, 1e-11);
    const res = rep.details.residuals as { durbinWatson: number; jarqueBera: { statistic: number } };
    expect(Number.isFinite(res.durbinWatson)).toBe(true);
    expect(metricsFor({ task: "regression", yTrue: yr, yPred: pr }).map((m) => m.id)).not.toContain("interval_coverage");
  });

  it("clustering: AMI and contingency = sklearn (noise label, single cluster)", () => {
    const rr = rng(9);
    const a = Array.from({ length: 90 }, () => Math.floor(rr() * 4));
    const b = a.map((v) => (rr() < 0.7 ? v : rr() < 0.3 ? -1 : Math.floor(rr() * 5)));
    const one = a.map(() => 0);
    const e = pyRef<{ ami: number[]; cont: number[][] }>(py("predictions/metrics-registry/04.py"), { a, b, one });
    const ami = (t: number[], p: number[]) => val(evaluateMetrics(ex, { task: "clustering", yTrue: t, yPred: p }, { ids: ["ami"], ci: false }), "ami")!;
    expect(Math.abs(ami(a, b) - e.ami[0]!)).toBeLessThan(1e-12);
    expect(Math.abs(ami(a, one) - e.ami[1]!)).toBeLessThan(1e-12);
    expect(Math.abs(ami(b, a) - e.ami[2]!)).toBeLessThan(1e-12);
    const rep = evaluateMetrics(ex, { task: "clustering", yTrue: a, yPred: b }, { ci: false });
    expect((rep.details.contingency as { counts: number[][] }).counts).toEqual(e.cont);
    expect(rep.details.noiseCount).toBe(b.filter((v) => v === -1).length);
  });

  it("the report picks metrics from the task and the available outputs", () => {
    const inp: MetricInput = { task: "anomaly", yTrue: yb, yPred: pb.map((v) => (v ? -1 : 1)), scores: s1 };
    const ids = metricsFor(inp).map((m) => m.id);
    expect(ids).toEqual(expect.arrayContaining(["anomaly_roc_auc", "anomaly_average_precision", "outlier_share"]));
    expect(ids).not.toContain("accuracy");
    const a = evaluateMetrics(ex, { task: "regression", yTrue: yr, yPred: pr }, { ids: ["mae"], ci: { nResamples: 50, seed: 1n } });
    const b = evaluateMetrics(ex, { task: "regression", yTrue: yr, yPred: pr }, { ids: ["mae"], ci: { nResamples: 50, seed: 1n } });
    expect(a.metrics[0]!.ci).toEqual(b.metrics[0]!.ci);
  });

  // Step 0 (Tests Completeness Scan), G4: no rows, and a missing (non-finite) value, for every metric of every
  // task. A metric gives a number only when it is defined: never NaN or ±∞ reported as a value, never a throw.
  it("every metric: no rows, and a non-finite input, give null (with a note) or a finite number (G4)", () => {
    const inputs: Array<[string, MetricInput]> = [
      ["regression, no rows", { task: "regression", yTrue: [], yPred: [] }],
      ["regression, a NaN prediction", { task: "regression", yTrue: [1, 2, 3, 4], yPred: [1.5, Number.NaN, 2.5, 4] }],
      ["regression, an infinite true value", { task: "regression", yTrue: [1, Number.POSITIVE_INFINITY, 3, 4], yPred: [1.5, 2, 2.5, 4] }],
      ["binary, no rows", { task: "binary", yTrue: [], yPred: [], proba: [], k: 2 }],
      ["binary, a NaN probability", { task: "binary", yTrue: [0, 1, 0, 1], yPred: [0, 1, 1, 1], proba: [0.8, 0.2, 0.3, 0.7, Number.NaN, Number.NaN, 0.1, 0.9], k: 2 }],
      ["multiclass, no rows", { task: "multiclass", yTrue: [], yPred: [], proba: [], k: 3 }],
    ];
    const bad: string[] = [];
    for (const [name, input] of inputs) {
      let r: MetricReport;
      try {
        r = evaluateMetrics(ex, input, { ci: false, details: false });
      } catch (e) {
        bad.push(`${name}: throws ${e instanceof Error ? e.message : String(e)}`);
        continue;
      }
      for (const m of r.metrics) if (m.value !== null && !Number.isFinite(m.value)) bad.push(`${name}: ${m.id} = ${m.value}`);
    }
    expect(bad).toEqual([]);
  });
});
