/**
 * The Documentation against the package: every export has its page, every public method, option and
 * result field its entry, and every example (each page's, and the TypeScript blocks of the texts and
 * of the package's README) compiles against the package's own types, importing "spinoml" by its name
 * as a user would.
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { repoRoot } from "./helpers";
import { blocksOfTexts, docsExamples } from "./docs-examples";
import { docsTree } from "../../website/docs/reference/tree";
import { walk, type ApiItem, type DocNode } from "../../website/docs/reference/model";
import { API } from "../../website/docs/reference/generated";
import * as root from "../src/index";
import * as preprocessing from "../src/preprocessing/index";

const all = walk(docsTree());

describe("the Documentation", () => {
  it("every export of the package has its view", () => {
    const ids = new Set(all.map((x) => x.node.id));
    const namespaces = new Set(API.categories.map((c) => c.namespace));
    const missing = [...Object.keys(root), ...Object.keys(preprocessing)].filter((name) => !ids.has(name) && !namespaces.has(name));
    expect(missing).toEqual([]);
    for (const c of API.categories.filter((x) => x.subpath)) expect(ids.has(c.id.replace(/_([a-z])/g, (_m, x: string) => x.toUpperCase())), c.id).toBe(true);
  });

  it("every public method, option and result field has its entry", () => {
    const entry = path.join(repoRoot, "package/src/index.ts");
    const config = ts.readConfigFile(path.join(repoRoot, "tsconfig.json"), ts.sys.readFile).config as { compilerOptions: object };
    const { options } = ts.convertCompilerOptionsFromJson(config.compilerOptions, repoRoot);
    const program = ts.createProgram([entry, path.join(repoRoot, "website/docs/assets.d.ts")], { ...options, noEmit: true });
    const checker = program.getTypeChecker();
    const own = path.join(repoRoot, "package/src") + path.sep;
    const isOwn = (d: ts.Declaration | undefined) => !!d && path.resolve(d.getSourceFile().fileName).startsWith(own);

    const names = (items: readonly ApiItem[] | undefined, into = new Set<string>()) => {
      for (const i of items ?? []) {
        for (const n of i.name.split(/[,/] ?/)) into.add(n.trim().replace(/^options\./, ""));
        names(i.children, into);
      }
      return into;
    };
    const documented = (node: DocNode | undefined) => {
      const p = node?.page();
      return p ? names([...(p.params ?? []), ...(p.returns ? [p.returns] : []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)]) : new Set<string>();
    };
    const missing: string[] = [];
    /** Parameters that another function returns (its page describes them). */
    const GIVEN = new Set(["outputs"]);
    /** Refused with an error that says what to use instead. */
    const REFUSED = new Set(["formatDataset: option output", "formatProfile: option output"]);
    /** The fields of an object type declared by the package (one level: the objects it holds are described in place). */
    const fields = (type: ts.Type): string[] => {
      const types = type.isUnion() ? type.types : [type];
      return types.flatMap((t) => {
        if (t.isIntersection()) return t.types.flatMap(fields);
        if (t.symbol?.name === "Promise" || checker.isArrayType(t)) return checker.getTypeArguments(t as ts.TypeReference).flatMap(fields);
        const d = t.symbol?.declarations?.[0];
        if (!d || !isOwn(d) || !(ts.isInterfaceDeclaration(d) || ts.isTypeLiteralNode(d))) return [];
        return t.getProperties().filter((x) => isOwn(x.declarations?.[0])).map((x) => x.name);
      });
    };
    const checkCall = (where: string, signature: ts.Signature, docs: Set<string>) => {
      for (const p of signature.getParameters().filter((x) => !GIVEN.has(x.name))) for (const f of fields(checker.getTypeOfSymbol(p))) if (!docs.has(f)) missing.push(`${where}: option ${f}`);
      for (const f of fields(signature.getReturnType())) if (!docs.has(f)) missing.push(`${where}: result ${f}`);
    };

    for (const exported of checker.getExportsOfModule(checker.getSymbolAtLocation(program.getSourceFile(entry)!)!)) {
      const symbol = exported.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(exported) : exported;
      const nodes = all.filter((x) => x.node.id === exported.name);
      const node = nodes[0]?.node;
      if (symbol.flags & ts.SymbolFlags.Function) {
        for (const s of checker.getTypeOfSymbol(symbol).getCallSignatures()) checkCall(exported.name, s, documented(node));
      } else if (symbol.flags & ts.SymbolFlags.Class && node?.children?.length && node.children[0]!.id === "instantiate" && !API.models.some((m) => m.cls === exported.name)) {
        const held = documented(node.children[0]);
        const members = [
          ...checker.getDeclaredTypeOfSymbol(symbol).getProperties(),
          ...checker.getTypeOfSymbol(symbol).getProperties().filter((x) => x.name !== "prototype"),
        ];
        for (const m of members) {
          const d = m.declarations?.[0];
          if (!isOwn(d) || ts.getCombinedModifierFlags(d!) & (ts.ModifierFlags.Private | ts.ModifierFlags.Protected) || !m.valueDeclaration || (ts.isClassElement(m.valueDeclaration) && m.valueDeclaration.name && ts.isPrivateIdentifier(m.valueDeclaration.name))) continue;
          if (ts.getJSDocCommentsAndTags(d!).some((c) => /internal/i.test(c.getText()))) continue;
          const name = m.name.startsWith("__@asyncIterator") ? "[Symbol.asyncIterator]" : m.name;
          if (!held.has(name)) missing.push(`${exported.name}.${name}`);
          // A method and a static method with the same name have a page each.
          const pages = node.children.filter((c) => c.id === m.name || c.id === `${m.name}Static`);
          if (pages.length) for (const s of checker.getTypeOfSymbol(m).getCallSignatures()) checkCall(`${exported.name}.${m.name}`, s, new Set(pages.flatMap((p) => [...documented(p)])));
        }
      }
    }
    expect([...new Set(missing)].filter((x) => !REFUSED.has(x))).toEqual([]);
  }, 120_000);

  it("every example compiles against the package's types", () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(repoRoot, "package/package.json"), "utf8")) as { exports: Record<string, { types?: string } | string> };
    const paths: Record<string, string[]> = {};
    for (const [key, entry] of Object.entries(pkg.exports)) {
      if (typeof entry === "string" || !entry.types) continue;
      const src = entry.types.replace(/^\.\/dist\/types\//, "").replace(/\.d\.ts$/, ".ts");
      paths[key === "." ? "spinoml" : `spinoml/${key.slice(2)}`] = [path.join(repoRoot, src)];
    }
    const examples = new Map(docsExamples().map(([name, code]) => [`${name.replace(/[ /]/g, "__")}.ts`, code]));
    const readme = fs.readFileSync(path.join(repoRoot, "package/README.md"), "utf8");
    [...readme.matchAll(/```js\n([\s\S]*?)```/g)].forEach((m, i) => examples.set(`readme_${i}.ts`, m[1]!));
    // The JavaScript of the integration pages: its other packages (express, fastify…) are not read.
    const others = new Set<string>();
    for (const [name, code] of blocksOfTexts("js")) {
      if (/<\w+[^>]*\/?>/.test(code)) continue;
      examples.set(`${name.replace(/[ /]/g, "__")}.js`, `// @ts-check\n${code}`);
      for (const m of code.matchAll(/from "([^"]+)"/g)) if (!m[1]!.startsWith("spinoml") && !m[1]!.startsWith("node:")) others.add(m[1]!);
    }
    examples.set("others.d.ts", [...others].map((m) => `declare module "${m}";`).join("\n"));
    expect(examples.size).toBeGreaterThan(250);
    const dir = path.join(repoRoot, "package/.docs-examples");
    const files = [...examples.keys()].map((f) => path.join(dir, f));
    const options: ts.CompilerOptions = {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.ESNext,
      moduleResolution: ts.ModuleResolutionKind.Bundler,
      lib: ["lib.es2022.d.ts", "lib.dom.d.ts"],
      strict: true,
      allowJs: true,
      skipLibCheck: true,
      resolveJsonModule: true,
      noEmit: true,
      types: ["node"],
      baseUrl: repoRoot,
      paths,
      moduleDetection: ts.ModuleDetectionKind.Auto,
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
        // JavaScript has no types: only what it calls and gives is checked.
        const text = ts.flattenDiagnosticMessageText(d.messageText, " ");
        if (f.endsWith(".js") && (![2305, 2322, 2339, 2345, 2353, 2551, 2554, 2561, 2724].includes(d.code) || /'(Window|HTML)/.test(text))) continue;
        const at = d.start !== undefined ? sf.getLineAndCharacterOfPosition(d.start).line + 1 : 0;
        problems.push(`${path.basename(f)}:${at} ${text}`);
      }
    }
    expect(problems).toEqual([]);
  }, 300_000);
});
