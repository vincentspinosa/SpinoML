import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import {
  computeHistogram,
  computeBoxPlot,
  computeMissingBars,
  computeScatter,
  computeCategoricalBars,
  computeEcdf,
  computeQqNormal,
  computeViolin,
  computeHexbin,
  computePairPlot,
  computeDendrogram,
  computeResidualVsFeatureFromSession,
  computeMetricBarsFromSession,
  linkageToDendrogram,
  chartValuesToCsv,
  toEchartsOption,
  freedmanDiaconisBinCount,
} from "../../src/charts";
import { runLeakSafeSession } from "../../src/training/session";
import { setPaletteFromCssText } from "../../src/styles/palette";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

beforeAll(() => {
  setPaletteFromCssText(
    fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"),
  );
});

async function dsFromCsv(text: string, id: string) {
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: id,
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

describe("inspection charts (P-34 + ECDF)", () => {
  let exports: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    exports = status.exports;
  });

  it("histogram uses FD rule clamped to [1,100]", async () => {
    const ds = await dsFromCsv(
      "x\n" +
        Array.from({ length: 100 }, (_, i) => `${i}`).join("\n") +
        "\n",
      "H",
    );
    const h = computeHistogram(exports, ds, "x");
    expect(h.rule).toBe("freedman_diaconis");
    expect(h.binCount).toBeGreaterThanOrEqual(1);
    expect(h.binCount).toBeLessThanOrEqual(100);
    expect(h.counts.reduce((a, b) => a + b, 0)).toBe(100);
    const bins = freedmanDiaconisBinCount(
      exports,
      Array.from({ length: 100 }, (_, i) => i),
    );
    expect(bins).toBe(h.binCount);
  });

  it("box plot uses type-7 quartiles and 1.5 IQR whiskers", async () => {
    const ds = await dsFromCsv(
      "x\n1\n2\n3\n4\n5\n6\n7\n8\n9\n100\n",
      "B",
    );
    const box = computeBoxPlot(exports, ds, "x");
    expect(box.q2).toBe(5.5);
    expect(box.outliers).toContain(100);
    expect(box.whiskerHigh).toBeLessThan(100);
  });

  it("missing bars count per column", async () => {
    const ds = await dsFromCsv("a,b\n1,\n,2\n3,4\n", "M");
    const m = computeMissingBars(ds);
    expect(m.missingCounts).toEqual([1, 1]);
  });

  it("scatter requires two numeric columns and drops incomplete pairs", async () => {
    const ds = await dsFromCsv("x,y\n1,2\n3,\n5,6\n", "Sc");
    const s = computeScatter(ds, "x", "y");
    expect(s.x).toHaveLength(2);
    expect(s.y).toEqual([2, 6]);
  });

  it("categorical bars top-20 with Other", async () => {
    const rows = ["c"];
    for (let i = 0; i < 25; i++) {
      for (let j = 0; j < 25 - i; j++) rows.push(`c${i}`);
    }
    const ds = await dsFromCsv(rows.join("\n") + "\n", "C");
    const bars = computeCategoricalBars(ds, "c", { topN: 20 });
    expect(bars.categories).toHaveLength(21); // 20 + Other
    expect(bars.categories[20]).toBe("Other");
    expect(bars.otherCount).toBeGreaterThan(0);
  });

  it("ECDF is monotone and ends at 1", async () => {
    const ds = await dsFromCsv("x\n3\n1\n2\n", "E");
    const e = computeEcdf(exports, ds, "x");
    expect(e.x).toEqual([1, 2, 3]);
    expect(e.f).toEqual([1 / 3, 2 / 3, 1]);
  });

  it("Normal Q-Q: Hazen positions, Wasm Φ⁻¹, quartile reference line", async () => {
    const ds = await dsFromCsv("x\n1\n2\n3\n4\n", "Q");
    const qq = computeQqNormal(exports, ds, "x");
    expect(qq.sample).toEqual([1, 2, 3, 4]);
    expect(qq.plottingPosition).toBe("hazen");
    // scipy.stats.norm.ppf(0.125) / ppf(0.875)
    expect(qq.theoretical[0]).toBeCloseTo(-1.1503493803760079, 12);
    expect(qq.theoretical[3]).toBeCloseTo(1.1503493803760079, 12);
    // Q1 = 1.75, Q3 = 3.25 (type 7); Φ⁻¹(0.75) = 0.6744897501960817
    const slope = 1.5 / (2 * 0.6744897501960817);
    expect(qq.referenceLine!.slope).toBeCloseTo(slope, 12);
    expect(qq.referenceLine!.intercept).toBeCloseTo(2.5, 12);
    const blom = computeQqNormal(exports, ds, "x", { plottingPosition: "blom" });
    expect(blom.theoretical[0]).toBeCloseTo(exports.specialInvNorm(0.625 / 4.25), 14);
  });

  it("violin: per-group Scott bandwidth by default; Silverman and common on request", async () => {
    const vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const ds = await dsFromCsv(
      "x,g\n" + vals.map((v, i) => `${v},${i < 5 ? "a" : "b"}`).join("\n") + "\n",
      "V",
    );
    const v = computeViolin(exports, ds, "x", { groupBy: "g" });
    expect(v.groupLabels).toEqual(["a", "b"]);
    expect(v.grid.length).toBe(64);
    expect(v.densities).toHaveLength(2);
    expect(v.densities[0]!.some((d) => d > 0)).toBe(true);
    // Group a = 1..5: σ = √2.5, Scott h = 1.06·σ·5^(−1/5).
    expect(v.bandwidthMode).toBe("per_group");
    expect(v.bandwidths[0]).toBeCloseTo(1.06 * Math.sqrt(2.5) * Math.pow(5, -0.2), 12);
    // Silverman on 1..10: σ = 3.0277, IQR = 4.5 → min(σ, 4.5/1.34 = 3.358) = σ.
    const s = computeViolin(exports, ds, "x", { bandwidthRule: "silverman", bandwidthMode: "common" });
    expect(s.bandwidth).toBeCloseTo(0.9 * Math.sqrt(55 / 6) * Math.pow(10, -0.2), 12);
  });

  it("hexbin counts equal nFinite", async () => {
    const ds = await dsFromCsv(
      "x,y\n" +
        Array.from({ length: 30 }, (_, i) => `${i % 5},${Math.floor(i / 5)}`).join(
          "\n",
        ) +
        "\n",
      "Hx",
    );
    const h = computeHexbin(ds, "x", "y", { gridSize: 8 });
    expect(h.nFinite).toBe(30);
    expect(h.counts.reduce((a, b) => a + b, 0)).toBe(30);
    expect(h.centersX).toHaveLength(h.counts.length);
  });

  it("dendrogram above the cap: seeded random sample, not the first rows", async () => {
    const rows = Array.from({ length: 30 }, (_, i) => `${i},${(i * 7) % 11}`);
    const ds = await dsFromCsv("a,b\n" + rows.join("\n") + "\n", "Dg");
    const d1 = computeDendrogram(exports, ds, ["a", "b"], { maxSamples: 8, seed: 3n });
    const d2 = computeDendrogram(exports, ds, ["a", "b"], { maxSamples: 8, seed: 3n });
    expect(d1.nSamples).toBe(8);
    expect(d1.nCompleteRows).toBe(30);
    expect(d1.segments).toEqual(d2.segments); // reproducible
    const d3 = computeDendrogram(exports, ds, ["a", "b"], { maxSamples: 8, seed: 4n, linkage: "average" });
    expect(d3.linkage).toBe("average");
    expect(d3.segments).not.toEqual(d1.segments);
  });

  it("histogram = numpy.histogram edges/counts (last bin closed)", async () => {
    const ds = await dsFromCsv("x\n0\n1\n1\n2\n2.5\n3\n", "Hist");
    const h = computeHistogram(exports, ds, "x", { binCount: 3 });
    expect(h.binEdges).toEqual([0, 1, 2, 3]);
    expect(h.counts).toEqual([1, 2, 3]); // np.histogram([0,1,1,2,2.5,3], 3)
    const c = computeHistogram(exports, await dsFromCsv("x\n5\n5\n", "Hc"), "x");
    expect(c.binEdges).toEqual([4.5, 5.5]);
  });

  it("hexbin: axes normalized — a wide x range does not squash y", async () => {
    const rows = Array.from({ length: 40 }, (_, i) => `${i * 1000},${i % 4}`);
    const ds = await dsFromCsv("x,y\n" + rows.join("\n") + "\n", "Hw");
    const h = computeHexbin(ds, "x", "y", { gridSize: 10 });
    // The 4 distinct y levels must not collapse into one row of hexagons.
    expect(new Set(h.centersY.map((v) => v.toFixed(6))).size).toBeGreaterThan(1);
    expect(h.counts.reduce((a, b) => a + b, 0)).toBe(40);
  });

  it("pair plot rejects >5 columns and builds upper-triangle pairs", async () => {
    const ds = await dsFromCsv(
      "a,b,c\n1,2,3\n4,5,6\n7,8,9\n",
      "P",
    );
    const p = computePairPlot(ds, ["a", "b", "c"]);
    expect(p.pairs).toHaveLength(3);
    expect(() =>
      computePairPlot(ds, ["a", "b", "c", "a", "b", "c"]),
    ).toThrow(/2…5/);
  });

  it("absorb-merge dendrogram yields n-1 merges of U-segments", () => {
    // SpinoML format: (survivor, absorbed) sample ids
    // merge 1 into 0, then 2 into 0
    const children = [0, 1, 0, 2];
    const distances = [0.5, 1.2];
    const { leafOrder, segments } = linkageToDendrogram(children, distances, 3);
    expect(leafOrder).toHaveLength(3);
    expect(new Set(leafOrder).size).toBe(3);
    expect(segments.length).toBe(6); // 3 segments × 2 merges
  });

  it("dendrogram uses agglomerative return_tree", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 12; i++) lines.push(`${i % 4},${i % 3}`);
    const ds = await dsFromCsv(lines.join("\n") + "\n", "D");
    const d = computeDendrogram(exports, ds, ["x", "y"]);
    expect(d.nSamples).toBe(12);
    expect(d.leafOrder).toHaveLength(12);
    expect(d.segments.length).toBeGreaterThan(0);
    expect(d.linkage).toBe("ward");
  });

  it("Train-session residual uses fitted model predictions (no re-fit)", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 40; i++) {
      const x = i / 39;
      lines.push(`${x},${3 * x + 1}`);
    }
    const ds = await dsFromCsv(lines.join("\n") + "\n", "SessR");
    const session = await runLeakSafeSession(exports, ds, {
      algorithmId: "linear_regression",
      featureRefs: ["x"],
      targetRef: "y",
    });
    const r = computeResidualVsFeatureFromSession(ds, session, "x");
    expect(r.nEval).toBe(session.nTest);
    expect(r.nTrain).toBe(session.nTrain);
    expect(r.residual).toHaveLength(session.nTest);
    expect(r.modelLabel).toContain("linear_regression");
    for (let i = 0; i < session.nTest; i++) {
      expect(r.residual[i]).toBeCloseTo(
        session.yTest[i]! - session.predictionsTest[i]!,
        12,
      );
    }
  });

  it("Train-session metric bars reuse session train/test metrics", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 40; i++) {
      const x = i / 39;
      lines.push(`${x},${2 * x}`);
    }
    const ds = await dsFromCsv(lines.join("\n") + "\n", "SessM");
    const session = await runLeakSafeSession(exports, ds, {
      algorithmId: "ridge",
      featureRefs: ["x"],
      targetRef: "y",
      alpha: 0.1,
    });
    const m = computeMetricBarsFromSession(ds, session);
    expect(m.modelLabel).toContain("ridge");
    for (const row of session.trainMetrics) {
      const hit = m.metrics.find(
        (x) => x.name === row.name && x.series === "train",
      );
      expect(hit?.value).toBe(row.value);
    }
    for (const row of session.testMetrics) {
      const hit = m.metrics.find(
        (x) => x.name === row.name && x.series === "test",
      );
      expect(hit?.value).toBe(row.value);
    }
  });

  it("echarts option and CSV export are produced for each kind", async () => {
    const small = await dsFromCsv("x,y,c\n1,2,a\n3,4,b\n5,6,a\n", "X");
    const lines = ["x,y"];
    for (let i = 0; i < 40; i++) lines.push(`${i},${2 * i}`);
    const big = await dsFromCsv(lines.join("\n") + "\n", "Big");
    const session = await runLeakSafeSession(exports, big, {
      algorithmId: "linear_regression",
      featureRefs: ["x"],
      targetRef: "y",
    });
    const charts = [
      computeHistogram(exports, small, "x"),
      computeBoxPlot(exports, small, "x"),
      computeMissingBars(small),
      computeScatter(small, "x", "y"),
      computeCategoricalBars(small, "c"),
      computeEcdf(exports, small, "x"),
      computeQqNormal(exports, small, "x"),
      computeViolin(exports, small, "x"),
      computeHexbin(small, "x", "y"),
      computePairPlot(small, ["x", "y"]),
      computeDendrogram(exports, big, ["x", "y"], { maxSamples: 20 }),
      computeResidualVsFeatureFromSession(big, session, "x"),
      computeMetricBarsFromSession(big, session),
    ];
    for (const c of charts) {
      const opt = toEchartsOption(c);
      expect(opt.series).toBeTruthy();
      const csv = chartValuesToCsv(c);
      expect(csv).toContain(`# kind=${c.kind}`);
      expect(csv.split("\n").length).toBeGreaterThan(3);
    }
  });
});
