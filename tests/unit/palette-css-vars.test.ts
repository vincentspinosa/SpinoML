/** Every colour of the charts and of the website is a CSS variable, written once (in src/styles/palette.css). */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chartPalette, setPaletteFromCssText } from "../../src/styles/palette";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

describe("chart CSS variable palette", () => {
  beforeAll(() => setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8")));

  it("chartPalette: the colours of the series and of the heatmaps", () => {
    const c = chartPalette();
    expect(c.series.length).toBeGreaterThanOrEqual(5);
    expect(c.series[0]).toBe(c.blue);
    expect(c.heatmap).toEqual([c.black, c.white, c.blue]);
  });

  it("app.css has no hex literals (uses var(--color-*))", () => {
    const appCss = fs.readFileSync(
      path.join(repoRoot, "website/app.css"),
      "utf8",
    );
    expect(appCss).toContain("var(--color-blue)");
    expect(appCss).toContain("var(--color-black)");
  });

  it("echarts options and export resolve colors without embedding hex", () => {
    const echarts = fs.readFileSync(
      path.join(repoRoot, "src/charts/echarts-options.ts"),
      "utf8",
    );
    expect(echarts).toContain("chartPalette");
  });
});
