/**
 * Every line of code of the Documentation, against the package: each example runs as a reader runs it,
 * each signature is the one of the package, each name and each command written in a sentence exists.
 * The landing page and the READMEs are in examples.test.ts, the tutorials in `npm run test:tutorials`.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import ts from "typescript";
import { repoRoot } from "./helpers";
import { blocksOfTexts, docsExamples } from "./docs-examples";
import { zipStore } from "../../tests/helpers/zip";
import { exampleFiles } from "../../website/docs/example-files";
import { API } from "../../website/docs/reference/generated";
import { docsTree } from "../../website/docs/reference/tree";
import { walk, type ApiItem } from "../../website/docs/reference/model";

const read = (f: string) => fs.readFileSync(path.join(repoRoot, f), "utf8");
const filesOf = (dir: string, ends: RegExp) =>
  (fs.readdirSync(path.join(repoRoot, dir), { recursive: true }) as string[]).map((f) => `${dir}/${f.replace(/\\/g, "/")}`).filter((f) => ends.test(f) && !f.includes("node_modules"));

describe("the examples of the Documentation", () => {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-docs-run-"));
  const files = path.join(work, "files");
  const examples = docsExamples();
  afterAll(() => fs.rmSync(work, { recursive: true, force: true, maxRetries: 5 }));

  /** Runs one example in a folder of its own, with the files it names. null: it works. */
  function run(name: string, code: string): Promise<{ error: string | null; folder: string }> {
    const folder = fs.mkdtempSync(path.join(work, "example-"));
    for (const f of fs.readdirSync(files)) if (code.includes(`"${f}"`)) fs.copyFileSync(path.join(files, f), path.join(folder, f));
    // An example that opens a server ends when the server listens.
    const js = ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
    fs.writeFileSync(path.join(folder, "example.mjs"), js.replace(/\.listen\(\d+\)/, ".listen(0, () => process.exit())"));
    const start = `import("./example.mjs").catch((e) => { console.error(e.name + ": " + e.message); process.exit(1); })`;
    return new Promise((resolve) => {
      let said = "";
      const child = spawn(process.execPath, ["--input-type=module", "-e", start], { cwd: folder, stdio: ["ignore", "ignore", "pipe"], timeout: 120_000 });
      child.stderr.on("data", (d) => (said += String(d)));
      child.on("close", (status) => resolve({ folder, error: status === 0 ? null : `${name}: ${said.trim().slice(0, 600) || "stopped after 2 minutes"}` }));
    });
  }

  beforeAll(async () => {
    fs.mkdirSync(path.join(work, "node_modules"));
    fs.symlinkSync(path.join(repoRoot, "package"), path.join(work, "node_modules/spinoml"), "junction");
    fs.mkdirSync(files);
    const data = exampleFiles();
    for (const [name, text] of Object.entries(data)) fs.writeFileSync(path.join(files, name), text);
    fs.writeFileSync(path.join(files, "customers.zip"), zipStore(["train.csv", "test.csv"].map((f) => ({ path: f, data: new TextEncoder().encode(data[f]!) }))));
    // The files that an example reads and that another one writes: they come from this one.
    const written: Record<string, string> = {
      "customers_script.json": "text data-preparation 1",
      "model.json": "text integrate/background-jobs 4",
      "churn_model.json": "models/TrainedModel/save",
      "churn_metrics.json": "models/TrainingResult/saveMetrics",
      "churn_outputs.json": "models/TrainingResult/saveOutputs",
      "logistic_config.json": "models/Model/saveConfig",
      "income_histogram.svg": "charts/Chart",
      "customers_semicolon.csv": "data/Dataset/toCsv",
    };
    const twoModels = `import { LogisticRegression, RandomForestClassifier } from "spinoml";
      const features = { include: ["age", "visits", "purchases"] };
      await (await new LogisticRegression().train("churned", "train.csv", { features })).model.save("logistic_model.json");
      await (await new RandomForestClassifier().train("churned", "train.csv", { features })).model.save("forest_model.json");`;
    const make = async (names: string[], from: string, code: string) => {
      const r = await run(from, code);
      expect(r.error).toBeNull();
      for (const f of names) fs.copyFileSync(path.join(r.folder, f), path.join(files, f));
    };
    const code = (page: string) => examples.find(([name]) => name === page)![1];
    for (const [file, page] of Object.entries(written)) await make([file], page, code(page));
    await make(["logistic_model.json", "forest_model.json"], "two models", twoModels);
    await make(["churn_prediction_run.json"], "models/PredictionRun", code("models/PredictionRun"));
  }, 300_000);

  it("each one runs, alone, as it is written", async () => {
    expect(examples.length).toBeGreaterThan(300);
    const left = [...examples];
    const errors: string[] = [];
    const one = async () => {
      for (let next = left.shift(); next; next = left.shift()) {
        const { error, folder } = await run(...next);
        if (error) errors.push(error);
        fs.rmSync(folder, { recursive: true, force: true, maxRetries: 5 });
      }
    };
    await Promise.all(Array.from({ length: Math.min(4, os.availableParallelism()) }, one));
    expect(errors.sort()).toEqual([]);
  }, 900_000);
});

/** The options type of each preprocessing function: they are exported by spinoml/preprocessing. */
const preprocessingOptions = new Set(API.categories.flatMap((c) => c.ops.map((o) => `${o.fn[0]!.toUpperCase()}${o.fn.slice(1)}Options`)));

describe("the names of the Documentation", () => {
  it("each signature is the one of the package: its parameters, their types and what it returns", () => {
    // [where, the text, what it describes]
    const texts: Array<[string, string, string]> = [];
    for (const { node, path: p } of walk(docsTree())) {
      const page = node.page();
      const where = p.join("/");
      const inside = (items: ApiItem[] | undefined, owner: string, at: string): void => {
        for (const i of items ?? []) {
          if (i.signature && !i.signature.startsWith("for await") && /^[A-Z]/.test(owner)) texts.push([`${where} ${at}`, i.signature, i.kind === "static method" ? `typeof S.${owner}` : `S.${owner}`]);
          inside(i.children, /(\w+)(?:\[\])?>?$/.exec(i.type ?? "")?.[1] ?? owner, `${at} › ${i.name}`);
        }
      };
      const owner = p[p.length - 2]!;
      inside(page.properties, owner, "properties");
      for (const b of page.blocks ?? []) inside(b.items, p[1] === "types" ? p[p.length - 1]! : owner, b.id);
      // What a run gives is described where the run is returned.
      if (page.returns) inside([{ ...page.returns, type: (page.returns.type ?? "").replace(/^(Training|Search)Run$/, "$1Result") }], owner, "returns");
      if (!page.signature || page.signature.startsWith("for await")) continue;
      for (const s of page.signature.split(/;\n/)) {
        const kind = s.startsWith("function ") ? "function" : s.startsWith("new ") ? "new" : page.kind;
        texts.push([where, s, kind === "function" ? "function" : kind === "new" ? "new" : /^(static|\w+\.)/.test(s) ? `typeof S.${/^(\w+)\./.exec(s)?.[1] ?? owner}` : `S.${owner}`]);
      }
    }
    expect(texts.length).toBeGreaterThan(250);

    // The types that the texts name are the exported ones.
    const known = new Set(["Promise", "Record", "Array", "ReadonlyArray", "Uint8Array", "ArrayBuffer"]);
    const named = [...new Set(texts.flatMap(([, text]) => text.replace(/"[^"]*"|\bnew \w+/g, "").match(/\b[A-Z]\w+\b(?!\.)/g) ?? []))].filter((n) => !known.has(n));
    const lines = [`import * as S from "spinoml";`, `import * as P from "spinoml/preprocessing";`, ...named.map((n) => `type ${n} = ${/Options$/.test(n) && preprocessingOptions.has(n) ? "P" : "S"}.${n};`)];
    texts.forEach(([, text, of], i) => {
      const s = text.replace(/;$/, "").replace(/^static |^function |^(?!new )\w+\.(?=\w+\()/, "").replace(/^(create|on)\("(\w+)"/, '$1(first: "$2"').replace(/<…>/, "<any>");
      const name = /^(?:new )?(\w+)/.exec(s)![1]!;
      const real = of === "function" ? `typeof S & typeof P)["${name}"]` : of === "new" ? `typeof S.${name})` : `${of})["${name}"]`;
      lines.push(`declare const real${i}: (${real};`);
      lines.push(of === "new" ? `declare class Doc${i} { constructor${s.slice(s.indexOf("("))} }` : `declare class Doc${i} { ${s.replace(/: this$/, `: ${of}`)}; }`);
    });
    const file = path.join(repoRoot, "package/.docs-signatures.ts");
    const { program, checker } = programOf(file, lines.join("\n"));
    const source = program.getSourceFile(file)!;
    const at = new Map<string, ts.Declaration>();
    for (const x of source.statements) {
      if (ts.isVariableStatement(x)) at.set(x.declarationList.declarations[0]!.name.getText(), x.declarationList.declarations[0]!);
      else if (ts.isClassDeclaration(x)) at.set(x.name!.text, x);
    }
    const unknown = program.getSemanticDiagnostics(source).map((d) => `${ts.flattenDiagnosticMessageText(d.messageText, " ")} (${source.text.split("\n")[source.getLineAndCharacterOfPosition(d.start!).line]})`);
    const show = (t: ts.Type) => checker.typeToString(t, undefined, ts.TypeFormatFlags.NoTruncation);
    const same = (a: ts.Type, b: ts.Type) => checker.isTypeAssignableTo(a, b) && checker.isTypeAssignableTo(b, a);
    const wrong: string[] = [];
    texts.forEach(([where, text, of], i) => {
      const type = checker.getTypeAtLocation(at.get(`real${i}`)!);
      const all = of === "new" ? type.getConstructSignatures() : type.getCallSignatures();
      const member = (at.get(`Doc${i}`) as ts.ClassDeclaration).members[0]! as ts.MethodDeclaration;
      const doc = checker.getSignatureFromDeclaration(member)!;
      const problem = (real: ts.Signature): string | null => {
        const a = member.parameters;
        if (a.length > real.parameters.length) return `${real.parameters.length} parameters`;
        for (const [k, p] of a.entries()) {
          const r = real.parameters[k]!;
          const d = r.valueDeclaration as ts.ParameterDeclaration;
          const optional = !!(d.questionToken ?? d.initializer);
          if ((p.name.getText() !== r.name && p.name.getText() !== "first") || (!!p.questionToken !== optional && all.length === 1)) return `the parameter ${k + 1} is ${r.name}${optional ? "?" : ""}`;
          const type = d.type ? checker.getTypeFromTypeNode(d.type) : checker.getTypeOfSymbolAtLocation(r, d);
          if (p.type && p.name.getText() !== "first" && !real.typeParameters && !same(checker.getTypeFromTypeNode(p.type), type)) return `${r.name} is ${show(type)}`;
        }
        for (const r of real.parameters.slice(a.length)) return `the parameter ${r.name} is missing`;
        return of === "new" || !member.type || text.includes("…") || real.typeParameters || same(doc.getReturnType(), real.getReturnType()) ? null : `it returns ${show(real.getReturnType())}`;
      };
      const problems = all.map(problem);
      if (!all.length) wrong.push(`${where}: ${text}: not in the package`);
      else if (problems.every(Boolean)) wrong.push(`${where}: ${text}: ${problems[0]}`);
    });
    expect([...unknown, ...wrong]).toEqual([]);
  }, 300_000);

  // The texts: those of the llms files are the ones of the Documentation (tests/site/llms.test.ts).
  const texts = ["README.md", "package/README.md", "package/llms.txt", "examples/apps/README.md", ...["package/llms", "website/tutorials/en", "website/legal/en"].flatMap((d) => filesOf(d, /\.md$/))].map((f) => [f, read(f)] as const);
  const words = (text: string): string[] => text.match(/[A-Za-z_]\w*/g) ?? [];
  const manifests = ["package.json", "package/package.json", ...filesOf("examples", /(package|tutorial)\.json$/)].map((f) => JSON.parse(read(f)) as Record<string, unknown>);

  it("each name written in a sentence exists: in the package, in a code that runs, or in OUTSIDE", () => {
    const known = new Set(OUTSIDE.split(/\s+/));
    for (const f of [...filesOf("package/src", /\.ts$/), ...filesOf("src", /\.ts$/)]) {
      const visit = (n: ts.Node): void => {
        if (ts.isIdentifier(n)) known.add(n.text);
        else if (ts.isStringLiteralLike(n) || ts.isTemplateHead(n) || ts.isTemplateMiddleOrTemplateTail(n)) for (const w of words(n.text)) known.add(w);
        ts.forEachChild(n, visit);
      };
      visit(ts.createSourceFile(f, read(f), ts.ScriptTarget.Latest));
    }
    for (const [, text] of texts) for (const m of text.matchAll(/^```\w*\n([\s\S]*?)^```/gm)) for (const w of words(m[1]!)) known.add(w);
    for (const f of filesOf("examples", /\.(mjs|cjs|jsx?|html|json)$/).filter((x) => !x.endsWith("output.json"))) for (const w of words(read(f))) known.add(w);
    for (const m of manifests) for (const w of words(JSON.stringify(m.scripts ?? {}))) known.add(w);
    const unknown: string[] = [];
    for (const [f, text] of texts)
      for (const m of text.replace(/^```[\s\S]*?^```/gm, "").matchAll(/(?<!`)`([^`\n]+)`(?!`)/g)) for (const w of words(m[1]!)) if (!known.has(w)) unknown.push(`${f}: \`${m[1]}\`: ${w}`);
    expect([...new Set(unknown)]).toEqual([]);
  }, 60_000);

  it("each command exists: the script it runs, the packages it installs, the version of Node.js", () => {
    const scripts = new Set(manifests.flatMap((m) => Object.keys((m.scripts ?? {}) as object)));
    const packages = new Set(["spinoml", ...manifests.flatMap((m) => [...["dependencies", "devDependencies", "peerDependencies", "optionalDependencies"].flatMap((k) => Object.keys((m[k] ?? {}) as object)), ...((m.packages ?? []) as string[]).map((x) => x.replace(/(?!^)@.*$/, ""))])]);
    const wrong: string[] = [];
    for (const [f, text] of texts) {
      for (const m of text.matchAll(/npm run (?:-s )?([\w:-]+)/g)) if (!scripts.has(m[1]!)) wrong.push(`${f}: ${m[0]}`);
      for (const m of text.matchAll(/npm install ([^`\n#]+)/g)) for (const name of m[1]!.trim().split(/\s+/)) if (!name.startsWith("-") && !packages.has(name)) wrong.push(`${f}: npm install ${name}`);
    }
    const oldest = Number(/\d+/.exec((manifests[1]!.engines as { node: string }).node)![0]);
    for (const [name, text] of [...blocksOfTexts("dockerfile"), ["the tutorial's Dockerfile", read("examples/tutorials/http-api/Dockerfile")] as const]) for (const m of text.matchAll(/FROM node:(\d+)/g)) if (Number(m[1]) < oldest) wrong.push(`${name}: ${m[0]}`);
    expect(wrong).toEqual([]);
  });
});

/** The names of the sentences that belong to other tools, to the data of the examples, or to a value that is described. */
const OUTSIDE = `
  T18 Age Male male TRUE York york YORK NEW Sales temperature island pixel_0 pixel_63 _train _validation new_file your_file mts tsx llms
  column_name column_1 column_2 column_3 price_2 lastRows newRow teal orange rgpd_shown README THIRD_PARTY_NOTICES Dockerfile engines assembly
  fit_intercept n_alphas l1_ratio max_depth min_samples_split min_samples_leaf min_impurity_decrease max_leaf_nodes min_weight_fraction_leaf max_features
  max_samples n_iter_no_change validation_fraction n_clusters estimator corr ColumnTransformer cross_validate coef_ feature_importances_ dump ConvergenceWarning
  pd predict_proba newton cholesky max_iter dialog showOpenDialog getPath userData jsonb rollup plugin external serverExternalPackages route
`;

function programOf(file: string, text: string): { program: ts.Program; checker: ts.TypeChecker } {
  const pkg = JSON.parse(read("package/package.json")) as { exports: Record<string, { types?: string } | string> };
  const paths: Record<string, string[]> = {};
  for (const [key, entry] of Object.entries(pkg.exports)) if (typeof entry !== "string" && entry.types) paths[key === "." ? "spinoml" : `spinoml/${key.slice(2)}`] = [path.join(repoRoot, entry.types.replace(/^\.\/dist\/types\//, "").replace(/\.d\.ts$/, ".ts"))];
  const options: ts.CompilerOptions = { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler, lib: ["lib.es2022.d.ts", "lib.dom.d.ts"], strict: true, noImplicitAny: false, skipLibCheck: true, resolveJsonModule: true, noEmit: true, types: ["node"], baseUrl: repoRoot, paths };
  const host = ts.createCompilerHost(options);
  const { readFile, fileExists, getSourceFile } = host;
  host.readFile = (f) => (path.resolve(f) === file ? text : readFile.call(host, f));
  host.fileExists = (f) => path.resolve(f) === file || fileExists.call(host, f);
  host.getSourceFile = (f, lang, ...more) => (path.resolve(f) === file ? ts.createSourceFile(f, text, lang, true) : getSourceFile.call(host, f, lang, ...more));
  const program = ts.createProgram([file], options, host);
  return { program, checker: program.getTypeChecker() };
}
