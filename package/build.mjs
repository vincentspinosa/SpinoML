#!/usr/bin/env node
/**
 * Build of the npm package: esbuild bundles package/src and the shared src/** it imports into dist/
 * (platform node, ESM, shared chunks so that a class is the same from every subpath), one entry per
 * package.json "exports" subpath. The package's code holds everything it needs: the
 * engine, the worker threads' program, the tutorial dataset and the palette (src/embedded), so an
 * application that uses it can be bundled. ECharts and Papa Parse stay npm dependencies. The engine
 * and the worker program are also written as files, for `SpinoML.configure({ enginePath, workerPath })`.
 * It refuses any code of the website in the bundle, and writes the type declarations (tsc; skipped with --no-dts).
 */
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const dir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(dir, "..");
const dist = path.join(dir, "dist");
const dts = !process.argv.includes("--no-dts");

/** Relative imports of the declarations, with their file ("./x" → "./x.js"): TypeScript's Node.js resolution (`nodenext`) needs it. */
function addTypeExtensions(folder) {
  for (const f of fs.readdirSync(folder, { recursive: true, encoding: "utf8" }).filter((x) => x.endsWith(".d.ts"))) {
    const file = path.join(folder, f);
    const text = fs.readFileSync(file, "utf8");
    const fixed = text.replace(/((?:\bfrom|\bimport)\s*\(?\s*")(\.\.?(?:\/[^"]*)?)(")/g, (all, before, target, after) => {
      const at = path.resolve(path.dirname(file), target);
      if (/\.(js|json)$/.test(target)) return all;
      if (fs.existsSync(`${at}.d.ts`)) return `${before}${target}.js${after}`;
      if (fs.existsSync(path.join(at, "index.d.ts"))) return `${before}${target}/index.js${after}`;
      throw new Error(`package build: ${f} imports "${target}", which has no declaration.`);
    });
    if (fixed !== text) fs.writeFileSync(file, fixed);
  }
}

const wasm = path.join(root, "build/spinoml-engine.wasm");
const source = path.join(root, "engines/assembly");
if (!fs.existsSync(wasm) || fs.readdirSync(source).some((f) => fs.statSync(path.join(source, f)).mtimeMs > fs.statSync(wasm).mtimeMs)) {
  console.error("package build: build/spinoml-engine.wasm is missing, or older than its source (run `npm run asbuild`).");
  process.exit(1);
}

// Entries: the package's subpaths (from package.json "exports", written by package-gen), the worker.
const pkg = JSON.parse(fs.readFileSync(path.join(dir, "package.json"), "utf8"));
const entryPoints = {};
for (const [sub, target] of Object.entries(pkg.exports)) {
  if (typeof target === "string") continue;
  const out = target.default.replace(/^\.\/dist\//, "").replace(/\.js$/, "");
  const source = target.types.replace(/^\.\/dist\/types\/package\//, "").replace(/\.d\.ts$/, ".ts");
  if (!fs.existsSync(path.join(dir, source))) throw new Error(`package build: ${sub} → ${source} does not exist`);
  entryPoints[out] = path.join(dir, source);
}

const nodeTarget = "node22.12";
const text = (file) => fs.readFileSync(path.join(root, file), "utf8");
const constant = (name, value) => ({ contents: `export const ${name} = () => ${value};`, loader: "js" });

/** math.js's formula parser, on its own. */
const parser = (
  await build({
    stdin: {
      contents: `import { create, parseDependencies, SymbolNodeDependencies } from "mathjs";
const math = create({ parseDependencies, SymbolNodeDependencies });
export const parse = math.parse;
export const SymbolNode = math.SymbolNode;`,
      resolveDir: root,
    },
    bundle: true,
    write: false,
    format: "cjs",
    platform: "node",
    target: nodeTarget,
    minify: true,
    legalComments: "none",
  })
).outputFiles[0].text;

/** math.js only parses formulas: that part alone is bundled, and run when a formula is first read. */
const mathjs = {
  name: "mathjs",
  setup(b) {
    b.onResolve({ filter: /^mathjs$/ }, (a) => (a.namespace === "file" && /[\\/]src[\\/]/.test(a.importer) && !/node_modules/.test(a.importer) ? { path: "lazy", namespace: "mathjs" } : undefined));
    b.onResolve({ filter: /^mathjs-parser$/, namespace: "mathjs" }, () => ({ path: "parser", namespace: "mathjs" }));
    b.onLoad({ filter: /^lazy$/, namespace: "mathjs" }, () => ({
      contents: `const lib = () => require("mathjs-parser");
export const parse = (...a) => lib().parse(...a);
export function SymbolNode(name) { return new (lib().SymbolNode)(name); }`,
      resolveDir: root,
    }));
    b.onLoad({ filter: /^parser$/, namespace: "mathjs" }, () => ({ contents: parser, loader: "js" }));
  },
};

/** What the package holds in its own code (src/embedded): the files, and ECharts loaded on demand. */
const embedded = (worker) => ({
  name: "embedded",
  setup(b) {
    b.onLoad({ filter: /[\\/]src[\\/]embedded[\\/]\w+\.ts$/ }, ({ path: file }) => {
      const name = path.basename(file, ".ts");
      if (name === "engine") return constant("engineBytes", `Buffer.from(${JSON.stringify(fs.readFileSync(wasm).toString("base64"))}, "base64")`);
      if (name === "worker") return constant("workerSource", JSON.stringify(worker));
      if (name === "tutorial") return constant("tutorialCsv", JSON.stringify(text("src/assets/breast-cancer-dataset.csv")));
      if (name === "palette") return constant("paletteCss", JSON.stringify(text("src/styles/palette.css")));
      return {
        contents: `let lib = null;
export const loadEcharts = async () => void (lib ??= await import("echarts"));
export const init = (...a) => lib.init(...a);`,
        resolveDir: root,
      };
    });
    const lazy = path.join(dir, "src/embedded/echarts.ts");
    b.onResolve({ filter: /^echarts$/ }, (a) => (a.importer === lazy ? { path: "echarts", external: true } : { path: lazy }));
  },
});

fs.rmSync(dist, { recursive: true, force: true });
// The worker threads' program: one self-contained file.
const worker = await build({
  entryPoints: { "runtime/worker-host": path.join(dir, "src/runtime/worker-host.ts") },
  outdir: dist,
  outExtension: { ".js": ".cjs" },
  bundle: true,
  format: "cjs",
  platform: "node",
  target: nodeTarget,
  minifyWhitespace: true,
  minifySyntax: true,
  plugins: [mathjs],
  metafile: true,
  legalComments: "eof",
  logLevel: "warning",
});
const result = await build({
  entryPoints,
  outdir: dist,
  bundle: true,
  splitting: true,
  format: "esm",
  platform: "node",
  target: nodeTarget,
  chunkNames: "chunks/[name]-[hash]",
  external: ["papaparse", "@resvg/resvg-js", "jpeg-js"],
  plugins: [mathjs, embedded(fs.readFileSync(path.join(dist, "runtime/worker-host.cjs"), "utf8"))],
  metafile: true,
  legalComments: "eof",
  logLevel: "warning",
});

// No code of the website in the package (tests/unit/package-no-website-import.test.ts checks direct imports; this checks the bundle).
const site = [...Object.keys(result.metafile.inputs), ...Object.keys(worker.metafile.inputs)].filter((f) => /(^|\/)website\/|node_modules\/(preact|@preact)\//.test(f.replace(/\\/g, "/")));
if (site.length) {
  console.error(`package build: code of the website reached the bundle:\n  ${site.join("\n  ")}`);
  process.exit(1);
}

fs.mkdirSync(path.join(dist, "engine"), { recursive: true });
fs.copyFileSync(wasm, path.join(dist, "engine/spinoml-engine.wasm"));
fs.copyFileSync(path.join(root, "LICENSE"), path.join(dir, "LICENSE"));

if (dts) {
  const tsc = path.join(root, "node_modules/typescript/bin/tsc");
  execFileSync(process.execPath, [tsc, "-p", path.join(dir, "tsconfig.build.json")], { stdio: "inherit", cwd: root });
  addTypeExtensions(path.join(dist, "types"));
  // The declarations as a Node.js project written in TypeScript reads them.
  const entries = Object.keys(entryPoints).map((e) => path.join(dist, "types/package/src", `${e}.d.ts`)).filter((f) => fs.existsSync(f));
  execFileSync(process.execPath, [tsc, "--noEmit", "--strict", "--module", "nodenext", "--moduleResolution", "nodenext", "--target", "es2022", "--types", "node", ...entries], { stdio: "inherit", cwd: root });
}

const size = Object.values(result.metafile.outputs).reduce((s, o) => s + o.bytes, 0);
console.log(`package build: ${Object.keys(entryPoints).length} entries, ${(size / 1024 / 1024).toFixed(2)} MiB of JavaScript${dts ? ", declarations" : ""}, engine copied.`);
