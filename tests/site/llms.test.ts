/**
 * `llms.txt` and the files of `llms/`, for AI coding tools: they hold the whole Documentation (every
 * page, entry and accepted value), the entry point names every file, and every file named exists.
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { llmsFiles, pagesWithoutFile } from "../../website/docs/reference/llms";
import { docsTree } from "../../website/docs/reference/tree";
import { API } from "../../website/docs/reference/generated";
import { walk, type ApiItem } from "../../website/docs/reference/model";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const files = llmsFiles();
const all = Object.values(files).join("\n");

describe("llms.txt and its files", () => {
  it("are the ones of the package", () => {
    const dir = path.join(repoRoot, "package");
    const there = ["llms.txt", ...(fs.readdirSync(path.join(dir, "llms"), { recursive: true, withFileTypes: true }) as fs.Dirent[]).filter((e) => e.isFile()).map((e) => path.relative(dir, path.join(e.parentPath, e.name)).split(path.sep).join("/"))];
    expect(there.sort()).toEqual(Object.keys(files).sort());
    for (const [file, text] of Object.entries(files)) expect(fs.readFileSync(path.join(dir, file), "utf8") === text, `${file}: run npm run package:gen`).toBe(true);
  });

  it("the entry point is short and names every file; every file named exists", () => {
    expect(files["llms.txt"]!.length).toBeLessThan(16_000);
    for (const file of Object.keys(files)) if (file !== "llms.txt") expect(files["llms.txt"]!.includes(file), file).toBe(true);
    for (const [file, text] of Object.entries(files)) for (const m of text.matchAll(/\bllms\/[\w/-]+\.md/g)) expect(files[m[0]] !== undefined, `${m[0]}, in ${file}`).toBe(true);
    for (const [file, text] of Object.entries(files)) {
      expect(text, file).not.toMatch(/\]\(#|: undefined\b|\{\{[\w-]+\}\}|\[object/);
      expect(text.length, file).toBeLessThan(32_000);
    }
  });

  it("they hold every page, every entry and every accepted value of the Documentation", () => {
    expect(pagesWithoutFile()).toEqual([]);
    const plain = (text: string) => text.replace(/[^\p{L}\p{N}]+/gu, "").toLowerCase();
    const held = plain(all.replace(/\]\([^)\s]*\)/g, "]"));
    const missing = new Set<string>();
    const say = (text: string) => plain(text.replace(/\]\([^)\s]*\)/g, "]"));
    /** Written once for all the operations, models or errors, at the top of their files. */
    const SAME: Record<string, RegExp> = {
      preprocessing: /^(data|options|returns|fitOn)$/,
      models: /^(params|algorithmId|label|pausable|train|search|preflight|saveConfig)$/,
      errors: /^(SpinoMLError|name|code|message|details|cause|report)$/,
    };
    const visit = (where: string, same: RegExp | null, depth = 0) => (i: ApiItem) => {
      if (!(same?.test(i.name) && depth < 2)) {
        if (!held.includes(say(i.summary))) missing.add(`${where} › ${i.name}: ${i.summary}`);
        for (const v of i.values ?? []) if (!held.includes(say(v.value + v.doc))) missing.add(`${where} › ${i.name}: ${v.value}`);
      } else if (i.name === "code") for (const m of i.summary.matchAll(/"[A-Z_]+"/g)) if (!all.includes(m[0])) missing.add(`${where}: the code ${m[0]}`);
      i.children?.forEach(visit(`${where} › ${i.name}`, same, depth + 1));
    };
    for (const { node, path: at } of walk(docsTree())) {
      // The page of a type repeats the lists of the pages that use it.
      if (at[1] === "types") continue;
      const p = node.page();
      [...(p.params ?? []), ...(p.returns ? [p.returns] : []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)].forEach(visit(at.join("/"), SAME[at[1] === "errors" ? "errors" : at[0] === "models" && !API.models.some((m) => m.cls === at[1]) ? "" : at[0]!] ?? null));
      if (p.example && at[0] !== "preprocessing" && at[1] !== "errors" && !(at[0] === "models" && at[2] === "instantiate") && !held.includes(plain(p.example)) && !["data", "models", "charts", "spinoml"].includes(at.join("/")) && !(at[0] === "charts" && node.children)) missing.add(`${at.join("/")}: its example`);
    }
    expect([...missing]).toEqual([]);
  });
});
