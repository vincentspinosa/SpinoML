/**
 * SPI-54: every chart/UI color is a CSS variable; each hex/rgb appears once
 * (only in src/styles/palette.css).
 */

import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  PALETTE_CSS_RELATIVE,
  PALETTE_VAR_NAMES,
  chartPalette,
  findColorLiterals,
  parsePaletteCss,
  setPaletteFromCssText,
} from "../../src/styles/palette";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

const SCAN_ROOTS = ["src", "scripts", "tests"];
const ALLOWED_FILES = new Set([
  path.join(repoRoot, PALETTE_CSS_RELATIVE),
  // The accuracy report is a standalone document (validation/report.html), not part of the app: its own colors.
  path.join(repoRoot, "scripts/accuracy-report.mjs"),
]);

/** Skip vendor / generated noise if any appear under scan roots. */
function shouldSkip(filePath: string): boolean {
  const base = path.basename(filePath);
  if (base.endsWith(".wasm") || base.endsWith(".map")) return true;
  if (filePath.includes(`${path.sep}node_modules${path.sep}`)) return true;
  if (filePath.includes(`${path.sep}build${path.sep}`)) return true;
  if (filePath.includes(`${path.sep}dist${path.sep}`)) return true;
  return false;
}

function walkFiles(dir: string, out: string[]): void {
  if (!fs.existsSync(dir)) return;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      if (ent.name === "node_modules" || ent.name === "build" || ent.name === "dist")
        continue;
      walkFiles(p, out);
    } else if (ent.isFile()) {
      if (/\.(ts|tsx|js|mjs|cjs|css|html|md)$/.test(ent.name)) out.push(p);
    }
  }
}

describe("SPI-54 chart CSS variable palette", () => {
  const palettePath = path.join(repoRoot, PALETTE_CSS_RELATIVE);
  let paletteText: string;

  beforeAll(() => {
    paletteText = fs.readFileSync(palettePath, "utf8");
    setPaletteFromCssText(paletteText);
  });

  it("palette.css defines all required --color-* variables with hex once each", () => {
    const map = parsePaletteCss(paletteText);
    for (const name of PALETTE_VAR_NAMES) {
      expect(map[name]).toMatch(/^#[0-9a-fA-F]{6}$/);
    }
    const literals = findColorLiterals(paletteText);
    // Each hex in palette.css must be unique (single source of truth)
    expect(new Set(literals).size).toBe(literals.length);
  });

  it("chartPalette series has as many colors as needed (no five-color cap)", () => {
    const c = chartPalette();
    expect(c.series.length).toBeGreaterThanOrEqual(5);
    expect(c.series[0]).toBe(c.blue);
    expect(c.heatmap).toEqual([c.black, c.white, c.blue]);
  });

  it("grep gate: no hex/rgb color literals outside palette.css", () => {
    const offenders: string[] = [];
    for (const root of SCAN_ROOTS) {
      const files: string[] = [];
      walkFiles(path.join(repoRoot, root), files);
      for (const file of files) {
        if (shouldSkip(file)) continue;
        if (ALLOWED_FILES.has(file)) continue;
        // This test file mentions hex only in expectations via palette API — still
        // allow comments that reference the rule, but ban actual #rrggbb literals.
        const text = fs.readFileSync(file, "utf8");
        const hits = findColorLiterals(text);
        if (hits.length) {
          offenders.push(
            `${path.relative(repoRoot, file)}: ${hits.join(", ")}`,
          );
        }
      }
    }
    expect(offenders, offenders.join("\n")).toEqual([]);
  });

  it("app.css has no hex literals (uses var(--color-*))", () => {
    const appCss = fs.readFileSync(
      path.join(repoRoot, "src/styles/app.css"),
      "utf8",
    );
    expect(findColorLiterals(appCss)).toEqual([]);
    expect(appCss).toContain("var(--color-blue)");
    expect(appCss).toContain("var(--color-black)");
  });

  it("echarts options and export resolve colors without embedding hex", () => {
    const echarts = fs.readFileSync(
      path.join(repoRoot, "src/charts/echarts-options.ts"),
      "utf8",
    );
    const exportImg = fs.readFileSync(
      path.join(repoRoot, "src/charts/export-image.ts"),
      "utf8",
    );
    expect(findColorLiterals(echarts)).toEqual([]);
    expect(findColorLiterals(exportImg)).toEqual([]);
    expect(echarts).toContain("chartPalette");
    expect(exportImg).toContain("chartPalette");
  });
});
