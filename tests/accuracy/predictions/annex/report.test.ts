/** Reports (engines plan 7.6): report model, self-contained HTML with SVG charts, Markdown. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import type { RoleMap } from "../../../../src/workspace/roles";
import { makeStep, newScript } from "../../../../src/pipeline";
import { runExperiment } from "../../../../src/evaluation/protocol";
import { compareRuns } from "../../../../src/experiments/compare-models";
import { evaluateBySubgroup } from "../../../../src/evaluation/subgroups";
import { evaluateMetrics } from "../../../../src/metrics/evaluate";
import { buildReportModel, renderReportHtml, renderReportMarkdown } from "../../../../src/report";
import { setPaletteFromCssText, clearPaletteCache } from "../../../../src/styles/palette";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const r = rng(12);
const g = () => r() + r() + r() + r() - 2;
const N = 100;
const A = Array.from({ length: N }, () => g() * 2);
const B = Array.from({ length: N }, () => g() * 30 + 50);
const GRP = Array.from({ length: N }, () => (r() < 0.5 ? "a" : "b"));
const YC = A.map((a, i) => (a + (B[i]! - 50) / 30 + 0.7 * g() > 0 ? "yes" : "no"));
const YR = A.map((a, i) => 2 * a + 0.05 * B[i]! + g());
const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const roles: RoleMap = { a: "feature", b: "feature", grp: "exclude", y: "target" };

describe("reports", () => {
  let ex: EngineExports;
  let dsC: CanonicalDataset;
  let dsR: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
    dsC = await createDataset({ id: "c", rowCount: N, columns: [fcol("a", A), fcol("b", B), scol("grp", GRP), scol("y", YC)] });
    dsR = await createDataset({ id: "r", rowCount: N, columns: [fcol("a", A), fcol("b", B), scol("grp", GRP), fcol("y", YR)] });
  });

  it("classification report: metrics = the registry on the out-of-fold predictions; SVG charts; no external resources", async () => {
    const script = newScript("prep");
    script.steps.push(makeStep("scale_standard", ["a", "b"], {}));
    const input = { dataset: dsC, roles, pipeline: script };
    const p = { kind: "stratified_kfold" as const, nFolds: 5, seed: 4 };
    const res = await runExperiment(ex, input, { algorithmId: "logistic_regression", protocol: p, permutationImportance: { nRepeats: 3 } });
    const other = await runExperiment(ex, input, { algorithmId: "knn_classifier", protocol: p });
    const model = buildReportModel(ex, res, { input, lineage: ["v1 import (data.csv)"], comparison: { other: "k-NN", result: compareRuns(ex, res, other) }, subgroups: evaluateBySubgroup(ex, res, dsC, "grp", { ci: { nResamples: 50 } }), metricOptions: { ci: { nResamples: 100 } } });
    const ref = evaluateMetrics(ex, { task: "binary", k: 2, yTrue: res.oof!.yTrue, yPred: res.oof!.predictions, proba: res.oof!.proba! }, { ci: { nResamples: 100 } });
    expect(model.metrics!.metrics.map((m) => [m.id, m.value, m.ci])).toEqual(ref.metrics.map((m) => [m.id, m.value, m.ci]));
    expect(model.pipeline[0]!.doc!.summary.length).toBeGreaterThan(10);
    expect(model.charts.map((c) => c.id)).toEqual(["fold_scores", "confusion", "reliability", "importances"]);
    expect(model.extras.map((t) => t.title)).toEqual([expect.stringMatching(/^Permutation importance/), "Comparison with k-NN (metric accuracy)", "Subgroups by grp"]);
    expect(model.metricDocs.find((d) => d.id === "roc_auc")!.reference).toMatch(/roc_auc_score/);
    const html = renderReportHtml(model);
    expect(html.startsWith("<!DOCTYPE html>")).toBe(true);
    expect((html.match(/<svg/g) ?? []).length).toBe(4);
    expect(html).not.toMatch(/(src|href)=["']?https?:/);
    expect(html).toContain("Metrics with 95% confidence intervals");
    expect(html).toContain("Standardize");
    expect(html).toContain("v1 import (data.csv)");
    const md = renderReportMarkdown(model);
    expect(md).toContain("| Metric | Value | Interval | Method | Direction |");
    expect(md).toContain("_Charts (");
  });

  it("regression hold-out report and clustering report; HTML escapes text", async () => {
    const res = await runExperiment(ex, { dataset: dsR, roles }, { algorithmId: "linear_regression", protocol: { kind: "holdout", test: 0.3, seed: 2 } });
    const m = buildReportModel(ex, res, { title: "Sales <model> & co", metricOptions: { ci: { nResamples: 50 } } });
    expect(m.charts.map((c) => c.id)).toEqual(["predicted_vs_actual", "residuals", "importances"]);
    expect(m.detailTables.map((t) => t.title)).toContain("Residual diagnostics");
    expect(m.metricSource).toBe("The test rows of the split.");
    const html = renderReportHtml(m);
    expect(html).toContain("<title>Sales &lt;model&gt; &amp; co</title>");
    const km = await runExperiment(ex, { dataset: dsR, roles: { a: "feature", b: "feature", grp: "exclude", y: "exclude" } }, { algorithmId: "kmeans", params: { nClusters: 3 }, protocol: { kind: "none" } });
    const mk = buildReportModel(ex, km);
    expect(mk.charts.map((c) => c.id)).toContain("cluster_sizes");
    expect(renderReportMarkdown(mk)).toContain("Cluster sizes");
  });

  it("works without a palette (no colours; browser defaults)", async () => {
    clearPaletteCache();
    const res = await runExperiment(ex, { dataset: dsR, roles }, { algorithmId: "ridge", protocol: { kind: "kfold", nFolds: 3 } });
    const html = renderReportHtml(buildReportModel(ex, res, { metricOptions: { ci: false } }));
    expect(html).toContain("<svg");
  });
});
