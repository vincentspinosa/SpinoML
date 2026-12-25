/**
 * Model comparison tests (7.2), experiment store (7.3), prediction on new data with
 * extrapolation flags and run prediction tables (7.4), subgroup evaluation (7.5).
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import type { RoleMap } from "../../../../src/workspace/roles";
import { delong, mcnemar, pairedT, wilcoxon } from "../../../../src/engine/compare-api";
import { runExperiment } from "../../../../src/evaluation/protocol";
import { buildModelFileV2 } from "../../../../src/evaluation/model-file";
import { compareRuns } from "../../../../src/experiments/compare-models";
import { addRun, createRunStore, parseRunStore, serializeRunStore } from "../../../../src/experiments/run-store";
import { predictNewData } from "../../../../src/predictions/predict";
import { oofPredictionTable, runPredictionTable, runTableToCsv } from "../../../../src/predictions/run-table";
import { evaluateBySubgroup } from "../../../../src/evaluation/subgroups";
import { evaluateMetrics } from "../../../../src/metrics/evaluate";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const r = rng(31);
const g = () => r() + r() + r() + r() - 2;
const N = 120;
const A = Array.from({ length: N }, () => g() * 2);
const B = Array.from({ length: N }, () => g());
const GRP = Array.from({ length: N }, () => ["north", "south", "west"][Math.floor(r() * 3)]!);
const YC = A.map((a, i) => (a + B[i]! + 0.8 * g() > 0 ? "yes" : "no"));
const YR = A.map((a, i) => 2 * a - B[i]! + g() * 0.5);
const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const roles: RoleMap = { a: "feature", b: "feature", grp: "exclude", y: "target" };

describe("comparison, store, prediction, subgroups", () => {
  let ex: EngineExports;
  let dsC: CanonicalDataset;
  let dsR: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    dsC = await createDataset({ id: "c", rowCount: N, columns: [fcol("a", A), fcol("b", B), scol("grp", GRP), scol("y", YC)] });
    dsR = await createDataset({ id: "r", rowCount: N, columns: [fcol("a", A), fcol("b", B), scol("grp", GRP), fcol("y", YR)] });
  });

  it("test kernels = statsmodels / SciPy (McNemar, paired t, Wilcoxon exact + approx, DeLong)", () => {
    const rr = rng(4);
    const d1 = Array.from({ length: 12 }, () => Math.round((rr() - 0.4) * 1000) / 100 + rr() * 1e-6);
    const d2 = Array.from({ length: 70 }, () => Math.round((rr() - 0.45) * 10)); // ties and zeros, approximation
    const y = Array.from({ length: 80 }, () => (rr() < 0.4 ? 1 : 0));
    const s1 = y.map((v) => v * 0.8 + rr());
    const s2 = y.map((v) => v * 0.5 + rr());
    const e = pyRef<Record<string, number[]>>(py("predictions/compare-predict/01.py"), { d1, d2, y, s1, s2 });
    const near = (a: number, b: number, tol: number, m: string) => expect(Math.abs(a - b), `${m}: ${a} vs ${b}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
    const mx = mcnemar(ex, 7, 2, true);
    near(mx.statistic, e.mx![0]!, 1e-12, "mcnemar exact stat");
    near(mx.pValue, e.mx![1]!, 1e-12, "mcnemar exact p");
    const mc = mcnemar(ex, 27, 12, false);
    near(mc.statistic, e.mc![0]!, 1e-12, "mcnemar chi2");
    near(mc.pValue, e.mc![1]!, 1e-10, "mcnemar chi2 p");
    const t = pairedT(ex, d1);
    near(t.statistic, e.t![0]!, 1e-12, "t");
    near(t.pValue, e.t![1]!, 1e-10, "t p");
    near(pairedT(ex, d1, 0.25).statistic, e.ct![0]!, 1e-12, "corrected t");
    const w1 = wilcoxon(ex, d1);
    expect(w1.exact).toBe(true);
    near(w1.statistic, e.w1![0]!, 0, "wilcoxon exact stat");
    near(w1.pValue, e.w1![1]!, 1e-12, "wilcoxon exact p");
    const w2 = wilcoxon(ex, d2);
    expect(w2.exact).toBe(false);
    near(w2.statistic, e.w2![0]!, 0, "wilcoxon approx stat");
    near(w2.pValue, e.w2![1]!, 1e-10, "wilcoxon approx p");
    const dl = delong(ex, y, s1, s2);
    [dl.aucA, dl.aucB, dl.z, dl.pValue].forEach((v, i) => near(v, e.dl![i]!, 1e-10, `delong ${i}`));
  });

  it("compareRuns: same folds → fold and row-level tests; different rows → blocked (MET-13); store round trip", async () => {
    const p = { kind: "stratified_kfold" as const, nFolds: 5, seed: 7 };
    const a = await runExperiment(ex, { dataset: dsC, roles }, { algorithmId: "logistic_regression", protocol: p });
    const b = await runExperiment(ex, { dataset: dsC, roles }, { algorithmId: "knn_classifier", protocol: p });
    const c = compareRuns(ex, a, b);
    expect(c.comparable).toBe(true);
    expect(c.folds!.a.length).toBe(5);
    expect(c.correctedT!.pValue).toBeGreaterThan(c.pairedT!.pValue); // the correction widens
    expect(c.mcnemar!.rows).toBe(N);
    expect(c.delong).not.toBeNull();
    expect(c.differences.map((d) => d.field)).toContain("algorithm");
    const other = await runExperiment(ex, { dataset: dsC, roles }, { algorithmId: "knn_classifier", protocol: { ...p, seed: 8 } });
    const blocked = compareRuns(ex, a, other);
    expect(blocked.comparable).toBe(false);
    expect(blocked.reason).toMatch(/MET-13/);
    const store = createRunStore();
    addRun(store, a, { name: "logit" });
    const s2 = addRun(store, b);
    expect(Object.isFrozen(s2.run.summary)).toBe(true);
    const back = parseRunStore(serializeRunStore(store));
    expect(back.snapshots.map((s) => s.name)).toEqual(["logit", "knn_classifier #2"]);
    expect(back.snapshots[0]!.run.summary.test!.accuracy!.mean).toBe(a.summary.test!.accuracy!.mean);
    expect(back.nextOrder).toBe(3);
    expect(() => parseRunStore('{"format":"x"}')).toThrow(/Not a SpinoML/);
  });

  it("prediction on new data: threshold, extrapolation flags (= NumPy Mahalanobis), metrics when the target is present", async () => {
    const res = await runExperiment(ex, { dataset: dsC, roles }, { algorithmId: "logistic_regression", protocol: { kind: "holdout", test: 0.25, seed: 2 } });
    const file = await buildModelFileV2(res);
    const newA = [0.1, -0.5, 25, 1.2, -3];
    const newB = [0.2, 0.4, 0.1, -9, 8];
    const newY = ["yes", "no", "yes", "no", "no"];
    const nd = await createDataset({ id: "n", rowCount: 5, columns: [fcol("a", newA), fcol("b", newB), scol("grp", ["north", "north", "south", "west", "west"]), scol("y", newY)] });
    const pr = await predictNewData(ex, file, nd);
    expect(pr.thresholdApplied).toBe(0.5);
    expect(pr.positiveClass).toBe("yes");
    expect(pr.extrapolation!.outOfRange[2]).toEqual(["a"]);
    expect(pr.extrapolation!.outOfRange[3]).toEqual(["b"]);
    expect(pr.extrapolation!.flagged.slice(2)).toEqual([true, true, true]);
    expect(pr.warnings.join(" ")).toMatch(/extrapolations/);
    const prof = res.final.trainingProfile!;
    const train = res.splits[0]!.nTrain;
    expect(prof.nRows).toBe(train);
    const trainIds = new Set(dsC.rowIds.filter((id) => !res.splits[0]!.evals[0]!.rowIds.includes(id)));
    const tr = dsC.rowIds.map((id, i) => (trainIds.has(id) ? [A[i]!, B[i]!] : null)).filter((x): x is number[] => !!x);
    const e = pyRef<{ d2: number[]; pct: number[] }>(py("predictions/compare-predict/02.py"), { tr, xn: newA.map((a, i) => [a, newB[i]!]) });
    pr.extrapolation!.mahalanobisPercentile.forEach((p, i) => expect(Math.abs(p - e.pct[i]!)).toBeLessThan(1e-9));
    expect(pr.metrics!.metrics.find((m) => m.id === "accuracy")!.value).toBe(evaluateMetrics(ex, { task: "binary", k: 2, yTrue: newY.map((v) => (v === "yes" ? 1 : 0)), yPred: pr.predictions.map((v) => (v === "yes" ? 1 : 0)) }, { ci: false }).metrics.find((m) => m.id === "accuracy")!.value);
    const strict = await predictNewData(ex, file, nd, { threshold: 0.99, metrics: false });
    expect(strict.predictions.filter((v) => v === "yes").length).toBeLessThanOrEqual(pr.predictions.filter((v) => v === "yes").length);
    expect(strict.metrics).toBeNull();
  });

  it("run prediction tables: partitions, probability / confidence columns for classifiers, residuals for regression only", async () => {
    const c = await runExperiment(ex, { dataset: dsC, roles }, { algorithmId: "logistic_regression", protocol: { kind: "kfold", nFolds: 4, seed: 1 } });
    const t = runPredictionTable(c);
    expect(t.columns).toEqual(["row_id", "partition", "repeat", "fold", "actual", "predicted", "p(no)", "p(yes)", "confidence"]);
    expect(t.rows.length).toBe(N);
    expect(oofPredictionTable(c)!.rows.length).toBe(N);
    const rg = await runExperiment(ex, { dataset: dsR, roles }, { algorithmId: "linear_regression", protocol: { kind: "holdout", test: 0.3, seed: 1 } });
    const tr = runPredictionTable(rg);
    expect(tr.columns.at(-1)).toBe("residual");
    expect(tr.columns).not.toContain("confidence");
    expect(runTableToCsv(tr).split("\n")[0]).toBe("row_id,partition,repeat,fold,actual,predicted,residual");
  });

  it("subgroup evaluation = metrics recomputed per group (sklearn), with intervals", async () => {
    const c = await runExperiment(ex, { dataset: dsC, roles }, { algorithmId: "logistic_regression", protocol: { kind: "stratified_kfold", nFolds: 5, seed: 3 } });
    const rep = evaluateBySubgroup(ex, c, dsC, "grp", { ci: { nResamples: 50 } });
    expect(rep.source).toBe("out_of_fold");
    expect(rep.groups.map((g) => g.value)).toEqual(["north", "south", "west"]);
    expect(rep.groups.reduce((s, g) => s + g.n, 0)).toBe(N);
    const at = new Map(dsC.rowIds.map((id, i) => [id, i]));
    const e = pyRef<number[]>(py("predictions/compare-predict/03.py"), { y: c.oof!.yTrue, p: c.oof!.predictions, g: c.oof!.rowIds.map((id) => GRP[at.get(id)!]!) });
    rep.groups.forEach((gr, i) => {
      const acc = gr.report.metrics.find((m) => m.id === "accuracy")!;
      expect(Math.abs(acc.value! - e[i]!)).toBeLessThan(1e-12);
      expect(acc.ci!.method).toBe("wilson");
    });
    expect(() => evaluateBySubgroup(ex, c, dsC, "a")).toThrow(/distinct values/);
  });

  it("host arena: packed allocations; heapReset frees; evaluateMetrics releases its buffers", () => {
    const a = ex.allocBytes(10);
    const b = ex.allocBytes(10);
    expect(b - a).toBe(16); // 16-byte aligned, packed (not one page per allocation)
    const mark = ex.heapMark();
    const c = ex.allocBytes(1000);
    ex.heapReset(mark);
    expect(ex.allocBytes(8)).toBe(c);
    const before = ex.heapMark();
    evaluateMetrics(ex, { task: "binary", k: 2, yTrue: [1, 0, 1, 0, 1, 0], yPred: [1, 0, 0, 0, 1, 1], proba: [0.2, 0.8, 0.7, 0.3, 0.6, 0.4, 0.9, 0.1, 0.3, 0.7, 0.4, 0.6] }, { ci: { nResamples: 100 } });
    expect(ex.heapMark()).toBe(before);
  });
});
