/** The two READMEs: their numbers are the code's, and their links lead somewhere. */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { API, chartKinds } from "../../website/docs/reference/generated";
import { docsTree } from "../../website/docs/reference/tree";
import { walk } from "../../website/docs/reference/model";
import { TUTORIALS } from "../../website/tutorials/tutorials";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (f: string) => fs.readFileSync(path.join(root, f), "utf8");
const READMES = ["README.md", "package/README.md"];

describe("READMEs", () => {
  it("every count is the code's, and the results are those of the last accuracy run", () => {
    const summary = JSON.parse(read("validation/summary.json")) as { metrics: unknown[]; totals: { passed: number; failed: number; skipped: number } };
    const matrix = JSON.parse(read("validation/matrix.json")) as { items: Array<{ status: string }> };
    const operations = API.categories.reduce((n, c) => n + c.ops.length, 0);
    const counts: Record<string, number> = { "types of ML models": API.models.filter((m) => !m.id.startsWith("dummy_")).length, "data operations": operations, operations, metrics: summary.metrics.length, "types of charts": chartKinds().length, items: matrix.items.length };
    for (const f of READMES) {
      const found = [...read(f).matchAll(/(\d+) (types of ML models|data operations|operations|metrics|types of charts|items)\b/g)];
      expect(found.length, f).toBeGreaterThanOrEqual(4);
      for (const m of found) expect(Number(m[1]), `${f}: ${m[0]}`).toBe(counts[m[2]!]);
    }
    const n = (v: number) => v.toLocaleString("en-US");
    const verified = matrix.items.filter((i) => i.status === "verified").length;
    expect(read("README.md")).toContain(`**${verified} of ${matrix.items.length} items verified**, with ${n(summary.totals.passed)} tests passed, ${summary.totals.skipped} skipped and ${summary.totals.failed} failed, and `);
    const cases = /and ([\d,]+) comparison cases in the last full run/.exec(read("README.md"))![1]!;
    expect(read("validation/report.html")).toContain(`${cases} recorded comparison cases`);
  });

  it("every link to a file, a section or a page of the website exists", () => {
    const pages = new Set(["docs", "tutorials", ...walk(docsTree()).map((x) => `docs/${x.path.join("/")}`), ...TUTORIALS.map((t) => `tutorials/${t.id}`)]);
    for (const f of READMES) {
      const text = read(f);
      const anchors = new Set([...text.matchAll(/^#+ (.+)$/gm)].map((m) => m[1]!.toLowerCase().replace(/[^\w\s-]/g, "").trim().replace(/\s+/g, "-")));
      for (const [, link] of text.matchAll(/\]\(([^)\s]+)\)/g)) {
        const where = `${f}: ${link}`;
        if (link!.startsWith("#")) expect(anchors.has(link!.slice(1)), where).toBe(true);
        else if (link!.startsWith("https://spinoml.com/#/")) expect(pages.has(link!.slice("https://spinoml.com/#/".length)), where).toBe(true);
        else if (!/^(https?|mailto):/.test(link!)) expect(fs.existsSync(path.join(root, path.dirname(f), link!)), where).toBe(true);
      }
    }
  });
});
