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
  computeMissingBars,
  computeScatter,
  computeCategoricalBars,
  computeHexbin,
  freedmanDiaconisBinCount,
} from "../../src/charts/compute";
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

describe("inspection charts", () => {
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

});
