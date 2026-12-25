/**
 * The NodeJS Documentation against the package (SDK Implementation, Step 14, D T7): every function
 * and class the package exports has its view, and every example (each view's, and the TypeScript
 * blocks of the Markdown pages and of the package's README) compiles against the SDK's own types, importing "spinoml" by its
 * name as a user would.
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { repoRoot } from "./helpers";
import { nodeTree } from "../../../src/docs/nodejs/tree";
import { walk } from "../../../src/docs/nodejs/model";
import { API } from "../../../src/docs/nodejs/generated";
import * as root from "../src/index";
import * as preprocessing from "../src/preprocessing/index";

const all = walk(nodeTree());

describe("NodeJS Documentation", () => {
  it("every export of the package has its view", () => {
    const ids = new Set(all.map((x) => x.node.id));
    const namespaces = new Set(API.categories.map((c) => c.namespace));
    const missing = [...Object.keys(root), ...Object.keys(preprocessing)].filter((name) => !ids.has(name) && !namespaces.has(name));
    expect(missing).toEqual([]);
    for (const c of API.categories.filter((x) => x.subpath)) expect(ids.has(c.id), c.id).toBe(true);
  });

  it("every example compiles against the SDK's types", () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(repoRoot, "sdk/node/package.json"), "utf8")) as { exports: Record<string, { types?: string } | string> };
    const paths: Record<string, string[]> = {};
    for (const [key, entry] of Object.entries(pkg.exports)) {
      if (typeof entry === "string" || !entry.types) continue;
      const src = entry.types.replace(/^\.\/dist\/types\//, "").replace(/\.d\.ts$/, ".ts");
      paths[key === "." ? "spinoml" : `spinoml/${key.slice(2)}`] = [path.join(repoRoot, src)];
    }
    const examples = new Map<string, string>();
    for (const { node, path: p } of all) {
      const page = node.page();
      if (page.example && p[0] !== "cli") examples.set(`${p.join("__")}.ts`, page.example);
    }
    for (const f of ["start", "install", "info"]) {
      const text = fs.readFileSync(path.join(repoRoot, `src/docs/en/nodejs/${f}.md`), "utf8");
      [...text.matchAll(/```ts\n([\s\S]*?)```/g)].forEach((m, i) => examples.set(`md_${f}_${i}.ts`, m[1]!));
    }
    const readme = fs.readFileSync(path.join(repoRoot, "sdk/node/README.md"), "utf8");
    [...readme.matchAll(/```ts\n([\s\S]*?)```/g)].forEach((m, i) => examples.set(`readme_${i}.ts`, m[1]!));
    expect(examples.size).toBeGreaterThan(300);
    const dir = path.join(repoRoot, "sdk/node/.docs-examples");
    const files = [...examples.keys()].map((f) => path.join(dir, f));
    const options: ts.CompilerOptions = {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.ESNext,
      moduleResolution: ts.ModuleResolutionKind.Bundler,
      lib: ["lib.es2022.d.ts", "lib.dom.d.ts"],
      strict: true,
      skipLibCheck: true,
      resolveJsonModule: true,
      noEmit: true,
      types: ["node"],
      baseUrl: repoRoot,
      paths,
      moduleDetection: ts.ModuleDetectionKind.Force,
    };
    const host = ts.createCompilerHost(options);
    const read = host.readFile.bind(host);
    const exists = host.fileExists.bind(host);
    const byPath = new Map(files.map((f, i) => [f, [...examples.values()][i]!]));
    host.readFile = (f) => byPath.get(path.resolve(f)) ?? read(f);
    host.fileExists = (f) => byPath.has(path.resolve(f)) || exists(f);
    host.getSourceFile = ((orig) => (f: string, lang: ts.ScriptTarget | ts.CreateSourceFileOptions) => {
      const text = byPath.get(path.resolve(f));
      return text !== undefined ? ts.createSourceFile(f, text, lang, true) : orig(f, lang);
    })(host.getSourceFile.bind(host));
    const program = ts.createProgram(files, options, host);
    const problems: string[] = [];
    for (const f of files) {
      const sf = program.getSourceFile(f)!;
      for (const d of [...program.getSyntacticDiagnostics(sf), ...program.getSemanticDiagnostics(sf)]) {
        const at = d.start !== undefined ? sf.getLineAndCharacterOfPosition(d.start).line + 1 : 0;
        problems.push(`${path.basename(f)}:${at} ${ts.flattenDiagnosticMessageText(d.messageText, " ")}`);
      }
    }
    expect(problems).toEqual([]);
  }, 300_000);
});
