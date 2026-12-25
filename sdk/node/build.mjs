#!/usr/bin/env node
/**
 * Build of the Node.js SDK (SDK Implementation, Step 4 A T3): esbuild bundles sdk/node/src and the
 * shared src/** it imports into dist/ (platform node, ESM, shared chunks so that a class is the same
 * from every subpath), one entry per package.json "exports" subpath, the bin and the worker entry.
 * ECharts, Papa Parse and math.js stay npm dependencies (not bundled). It copies the engine
 * (build/spinoml-engine.wasm → dist/engine/) and the repository LICENSE, refuses any UI code in
 * the bundle, and writes the type declarations (tsc; skipped with --no-dts).
 */
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const dir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(dir, "../..");
const dist = path.join(dir, "dist");
const dts = !process.argv.includes("--no-dts");

const wasm = path.join(root, "build/spinoml-engine.wasm");
if (!fs.existsSync(wasm)) {
  console.error("sdk build: build/spinoml-engine.wasm is missing (run `npm run asbuild`).");
  process.exit(1);
}

// Entries: the package's subpaths (from package.json "exports", written by sdk-gen), the bin, the worker.
const pkg = JSON.parse(fs.readFileSync(path.join(dir, "package.json"), "utf8"));
const entryPoints = {};
for (const [sub, target] of Object.entries(pkg.exports)) {
  if (typeof target === "string") continue;
  const out = target.import.replace(/^\.\/dist\//, "").replace(/\.js$/, "");
  const source = target.types.replace(/^\.\/dist\/types\/sdk\/node\//, "").replace(/\.d\.ts$/, ".ts");
  if (!fs.existsSync(path.join(dir, source))) throw new Error(`sdk build: ${sub} → ${source} does not exist`);
  entryPoints[out] = path.join(dir, source);
}
entryPoints["cli/main"] = path.join(dir, "src/cli/main.ts");
entryPoints["runtime/worker-host"] = path.join(dir, "src/runtime/worker-host.ts");

fs.rmSync(dist, { recursive: true, force: true });
const result = await build({
  entryPoints,
  outdir: dist,
  bundle: true,
  splitting: true,
  format: "esm",
  platform: "node",
  target: "node22",
  chunkNames: "chunks/[name]-[hash]",
  external: ["echarts", "echarts/*", "papaparse", "mathjs", "@resvg/resvg-js", "jpeg-js"],
  metafile: true,
  legalComments: "eof",
  logLevel: "warning",
});

// No website UI in the package (the guardrail test checks direct imports; this checks the bundle).
const ui = Object.keys(result.metafile.inputs).filter((f) => /(^|\/)src\/ui\/|node_modules\/(preact|@preact)\//.test(f.replace(/\\/g, "/")));
if (ui.length) {
  console.error(`sdk build: UI code reached the bundle:\n  ${ui.join("\n  ")}`);
  process.exit(1);
}

fs.mkdirSync(path.join(dist, "engine"), { recursive: true });
fs.copyFileSync(wasm, path.join(dist, "engine/spinoml-engine.wasm"));
fs.mkdirSync(path.join(dist, "assets"), { recursive: true });
fs.copyFileSync(path.join(root, "src/assets/breast-cancer-dataset.csv"), path.join(dist, "assets/breast-cancer-dataset.csv"));
// The chart palette (the website's colours: charts are drawn with them).
fs.copyFileSync(path.join(root, "src/styles/palette.css"), path.join(dist, "assets/palette.css"));
fs.copyFileSync(path.join(root, "LICENSE"), path.join(dir, "LICENSE"));
fs.chmodSync(path.join(dist, "cli/main.js"), 0o755);

if (dts) {
  const tsc = path.join(root, "node_modules/typescript/bin/tsc");
  execFileSync(process.execPath, [tsc, "-p", path.join(dir, "tsconfig.build.json")], { stdio: "inherit", cwd: root });
}

const size = Object.values(result.metafile.outputs).reduce((s, o) => s + o.bytes, 0);
console.log(`sdk build: ${Object.keys(entryPoints).length} entries, ${(size / 1024 / 1024).toFixed(2)} MiB of JavaScript${dts ? ", declarations" : ""}, engine copied.`);
