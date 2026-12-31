/**
 * The Documentation is complete: every argument, option, field and accepted value of the package, read
 * from its TypeScript types at every depth, has its entry; and the Documentation names nothing that
 * does not exist. A new option without a text makes this test fail.
 */
import { describe, expect, it } from "vitest";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import { API } from "../../website/docs/reference/generated";
import { walk, type ApiItem, type DocNode } from "../../website/docs/reference/model";
import { docsTree } from "../../website/docs/reference/tree";
import { TYPES } from "../../website/docs/reference/types";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const all = walk(docsTree());
const entry = path.join(repoRoot, "package/src/index.ts");
const config = ts.readConfigFile(path.join(repoRoot, "tsconfig.json"), ts.sys.readFile).config as { compilerOptions: object };
const { options } = ts.convertCompilerOptionsFromJson(config.compilerOptions, repoRoot);
const program = ts.createProgram([entry, path.join(repoRoot, "website/docs/assets.d.ts")], { ...options, noEmit: true });
const checker = program.getTypeChecker();
const exported = new Map(checker.getExportsOfModule(checker.getSymbolAtLocation(program.getSourceFile(entry)!)!).map((s) => [s.name, s.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(s) : s]));

const isOwn = (d: ts.Declaration | undefined) => !!d && [path.join(repoRoot, "package/src"), path.join(repoRoot, "src")].some((dir) => path.resolve(d.getSourceFile().fileName).startsWith(dir + path.sep));
const CONTAINERS = new Set(["Promise", "Partial", "Omit"]);

/** A type without what holds it: `Promise<X[]> | null` → the members of X; `Record<string, X>` → X. */
function members(type: ts.Type | readonly ts.Type[], depth = 0): ts.Type[] {
  if (Array.isArray(type)) return type.flatMap((t: ts.Type) => members(t, depth));
  return membersOf(type as ts.Type, depth);
}
function membersOf(type: ts.Type, depth: number): ts.Type[] {
  if (depth > 6) return [];
  if (type.flags & ts.TypeFlags.TypeParameter) {
    const limit = checker.getBaseConstraintOfType(type);
    return limit ? members(limit, depth + 1) : [];
  }
  if (type.isUnion()) return type.types.flatMap((t) => members(t, depth + 1));
  if (checker.isArrayType(type) || checker.isTupleType(type) || CONTAINERS.has(type.symbol?.name ?? "")) return checker.getTypeArguments(type as ts.TypeReference).flatMap((t) => members(t, depth + 1));
  const index = checker.getIndexInfosOfType(type);
  if (index.length && !type.getProperties().length) return index.flatMap((i) => members(i.type, depth + 1));
  return [type];
}
const literals = (type: ts.Type | readonly ts.Type[]) => new Set(members(type).filter((t) => t.isStringLiteral() || t.isNumberLiteral()).map((t) => JSON.stringify((t as ts.LiteralType).value)));
/** The fields of the plain objects that a type holds (not those of a class). */
function fields(type: ts.Type | readonly ts.Type[]): Map<string, { types: ts.Type[]; optional: boolean }> {
  const out = new Map<string, { types: ts.Type[]; optional: boolean }>();
  const objects = members(type).filter((t) => t.symbol?.declarations?.some((d) => isOwn(d) && !ts.isClassDeclaration(d) && !ts.isFunctionLike(d)) || t.isIntersection());
  for (const t of objects) {
    for (const p of t.getProperties()) {
      if (!isOwn(p.declarations?.[0])) continue;
      const optional = !!(p.flags & ts.SymbolFlags.Optional) || out.get(p.name)?.optional === true || (objects.length > 1 && !objects.every((o) => o.getProperty(p.name)));
      out.set(p.name, { types: [...(out.get(p.name)?.types ?? []), checker.getTypeOfSymbol(p)], optional });
    }
  }
  return out;
}

const splitNames = (name: string) => name.split(/, ?| \/ /).map((n) => n.replace(/^options\./, ""));
const typeNames = (type: string | undefined) => [...(type ?? "").matchAll(/\b[A-Z]\w+\b/g)].map((m) => m[0]).filter((n) => TYPES[n]);
/** An entry's own list, else the one of the type it names. */
const childrenOf = (i: ApiItem): ApiItem[] | null => i.children ?? (typeNames(i.type).map((n) => TYPES[n]!.children).find(Boolean) || null);
const valuesOf = (i: ApiItem) => new Set([...(i.values ?? []), ...typeNames(i.type).flatMap((n) => TYPES[n]!.values ?? [])].map((v) => v.value));
const problems: string[] = [];
const seen = new Set<string>();
/** Refused with an error that says what to use instead. */
const REFUSED = new Set(["formatDataset(options).output: no entry", "formatProfile(options).output: no entry"]);
const report = (text: string) => void (problems.includes(text) || REFUSED.has(text) || problems.push(text));


function check(where: string, type: ts.Type | readonly ts.Type[], item: ApiItem, input: boolean): void {
  const key = `${where}|${[type].flat().map((t) => checker.typeToString(t as ts.Type)).join("|")}`;
  if (seen.has(key)) return;
  seen.add(key);
  const given = literals(type);
  const said = valuesOf(item);
  for (const v of given) if (!said.has(v)) report(`${where}: the value ${v} is not explained`);
  const open = members(type).some((t) => t.flags & (ts.TypeFlags.String | ts.TypeFlags.Number | ts.TypeFlags.Unknown | ts.TypeFlags.Any));
  if (!open) for (const v of said) if (/^["\d-]/.test(v) && !given.has(v)) report(`${where}: the value ${v} does not exist`);
  const real = fields(type);
  if (!real.size) return;
  const docs = childrenOf(item);
  if (!docs) {
    if (typeNames(item.type).some((n) => TYPES[n]!.more)) return;
    report(`${where}: its fields are not explained (${[...real.keys()].join(", ")})`);
    return;
  }
  checkFields(where, real, docs, input && !!item.children);
}

function checkFields(where: string, real: ReturnType<typeof fields>, docs: readonly ApiItem[], input: boolean): void {
  const named = new Map(docs.flatMap((d) => splitNames(d.name).map((n) => [n, d] as const)));
  for (const [name, f] of real) {
    const d = named.get(name);
    if (!d) {
      report(`${where}.${name}: no entry`);
      continue;
    }
    if (input && d.required !== undefined && d.required === f.optional) report(`${where}.${name}: said ${d.required ? "required" : "optional"}, and it is not`);
    if (input && d.kind !== "method" && d.required === undefined) report(`${where}.${name}: required or optional?`);
    check(`${where}.${name}`, f.types, d, input);
  }
  for (const name of named.keys()) if (!real.has(name) && !/^[[(]/.test(name)) report(`${where}.${name}: does not exist`);
}

/** The parameters and the result of a call, against the entries of its page. */
function checkCall(where: string, signature: ts.Signature, page: DocNode): void {
  const p = page.page();
  const given = p.params ?? [];
  for (const s of signature.getParameters()) {
    const d = given.find((x) => x.name === s.name);
    if (!d) {
      report(`${where}(${s.name}): no entry`);
      continue;
    }
    const extra = given.filter((x) => x.name.startsWith(`${s.name}.`)).map((x) => ({ ...x, name: x.name.slice(s.name.length + 1) }));
    const item = extra.length ? { ...d, children: [...(childrenOf(d) ?? []), ...extra] } : d;
    check(`${where}(${s.name})`, checker.getTypeOfSymbol(s), item, true);
  }
  if (p.returns) check(`${where} →`, signature.getReturnType(), p.returns, false);
}

describe("the Documentation is complete", () => {
  it("every argument, field and value of the functions and classes, at every depth, and nothing else", () => {
    problems.length = 0;

    for (const [name, symbol] of exported) {
      const node = all.find((x) => x.node.id === name && x.path[1] !== "types")?.node;
      if (symbol.flags & ts.SymbolFlags.Function) {
        for (const s of checker.getTypeOfSymbol(symbol).getCallSignatures()) checkCall(name, s, node!);
      } else if (symbol.flags & ts.SymbolFlags.Class && node?.children?.[0]?.id === "instantiate" && !API.models.some((m) => m.cls === name)) {
        const held = node.children[0].page().properties ?? [];
        for (const m of [...checker.getDeclaredTypeOfSymbol(symbol).getProperties(), ...checker.getTypeOfSymbol(symbol).getProperties()]) {
          const d = m.declarations?.[0];
          if (m.name === "prototype" || m.name.startsWith("__") || !isOwn(d) || ts.getCombinedModifierFlags(d!) & (ts.ModifierFlags.Private | ts.ModifierFlags.Protected) || ts.getJSDocCommentsAndTags(d!).some((c) => /internal/i.test(c.getText()))) continue;
          const type = checker.getTypeOfSymbol(m);
          const calls = type.getCallSignatures();
          if (!calls.length) {
            const item = held.find((x) => splitNames(x.name).includes(m.name));
            if (item) check(`${name}.${m.name}`, type, item, false);
            continue;
          }
          const isStatic = !!(ts.getCombinedModifierFlags(d!) & ts.ModifierFlags.Static);
          const page = node.children.find((c) => c.id === (isStatic && node.children!.some((x) => x.id === `${m.name}Static`) ? `${m.name}Static` : m.name));
          if (page) for (const s of calls) checkCall(`${name}.${m.name}`, s, page);
        }
      }
    }
    expect(problems).toEqual([]);
  }, 120_000);

  it("every type has its page, is exported, and has these fields and values", () => {
    problems.length = 0;
    for (const [name, t] of Object.entries(TYPES)) {
      const symbol = exported.get(name);
      if (!symbol) {
        report(`${name}: not exported by the package`);
        continue;
      }
      if (t.children || t.values) check(name, checker.getDeclaredTypeOfSymbol(symbol), { name, kind: "field", summary: t.summary, ...(t.children ? { children: t.children } : {}), ...(t.values ? { values: t.values } : {}) }, false);
    }
    for (const [name, symbol] of exported) if (symbol.flags & (ts.SymbolFlags.Interface | ts.SymbolFlags.TypeAlias) && !TYPES[name] && !/Params$/.test(name)) report(`${name}: exported, and has no page`);
    expect(problems).toEqual([]);
  });

  it("every type named by an entry is explained", () => {
    const KNOWN = new Set(["Promise", "Array", "ReadonlyArray", "Record", "Readonly", "Uint8Array", "ArrayBuffer", "AbortSignal", "Date", "PromiseLike", "EChartsOption", "Omit", "DD", "MM", "YYYY", "A", "B"]);
    const unknown = new Set<string>();
    const pages = new Set(all.map((x) => x.node.id));
    const visit = (i: ApiItem) => {
      for (const m of (i.type ?? "").replace(/"[^"]*"/g, "").matchAll(/\b[A-Z]\w*\b/g)) if (!KNOWN.has(m[0]) && !TYPES[m[0]] && !pages.has(m[0]) && !/^[A-Z]\w+(Params|Options)$/.test(m[0])) unknown.add(`${m[0]} (${i.name})`);
      i.children?.forEach(visit);
    };
    for (const { node } of all) {
      const p = node.page();
      [...(p.params ?? []), ...(p.returns ? [p.returns] : []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)].forEach(visit);
    }
    expect([...unknown]).toEqual([]);
  });

  it("every accepted value has a meaning", () => {
    const empty: string[] = [];
    const visit = (where: string) => (i: ApiItem) => {
      for (const v of i.values ?? []) if (!v.doc.trim()) empty.push(`${where} › ${i.name}: ${v.value}`);
      i.children?.forEach(visit(where));
    };
    for (const { node, path: at } of all) {
      const p = node.page();
      [...(p.params ?? []), ...(p.returns ? [p.returns] : []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)].forEach(visit(at.join("/")));
    }
    expect(empty).toEqual([]);
  });
});
