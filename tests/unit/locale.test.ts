import { describe, expect, it } from "vitest";
import en from "../../src/locales/en.json";
import { assertCatalogComplete, t } from "../../src/i18n/translate";

describe("locale skeleton", () => {
  it("en catalog has well-formed keys", () => {
    expect(assertCatalogComplete(en as Record<string, string>)).toEqual([]);
  });

  it("interpolates version", () => {
    expect(t("app.version", { version: "1.0.0" })).toBe("SpinoML 1.0.0");
  });
});

// Step 0 (Tests Completeness Scan), N13: every text key the code asks for exists, so a page never shows a raw key.
describe("every key used in the code is in the catalog", () => {
  it("t(\"…\") with a literal key", async () => {
    const fs = await import("node:fs");
    const path = await import("node:path");
    const root = path.resolve(path.dirname((await import("node:url")).fileURLToPath(import.meta.url)), "../../src");
    const files: string[] = [];
    const walk = (d: string) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else if (/\.(ts|tsx)$/.test(e.name)) files.push(p); } };
    walk(root);
    const missing = new Set<string>();
    for (const f of files) for (const m of fs.readFileSync(f, "utf8").matchAll(/\bt\("([a-zA-Z0-9_.-]+)"/g)) if (!(m[1]! in (en as Record<string, string>))) missing.add(`${m[1]} (${path.relative(root, f)})`);
    expect([...missing]).toEqual([]);
  });
});
