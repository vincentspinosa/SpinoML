/**
 * The package: the build gives every "exports" subpath,
 * the worker and the engine; the generated files are up to date; the built package works from
 * a plain Node process (no test runner), and importing it starts nothing.
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { execFileSync } from "node:child_process";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir } from "./data-helpers";
import { repoRoot } from "./helpers";

const folder = path.join(repoRoot, "package");
const pkg = JSON.parse(fs.readFileSync(path.join(folder, "package.json"), "utf8")) as { name: string; type: string; exports: Record<string, string | { types: string; default: string }>; dependencies: Record<string, string> };

describe("package", () => {
  it("name, ESM, the pinned dependencies", () => {
    const root = JSON.parse(fs.readFileSync(path.join(repoRoot, "package.json"), "utf8")) as { dependencies: Record<string, string> };
    expect(pkg.name).toBe("spinoml");
    expect(pkg.type).toBe("module");
    for (const d of ["echarts", "papaparse"]) expect(pkg.dependencies[d], d).toBe(root.dependencies[d]);
  });

  it("every exports subpath, the worker and the engine are built", () => {
    for (const [sub, t] of Object.entries(pkg.exports)) {
      if (typeof t === "string") continue;
      expect(fs.existsSync(path.join(folder, t.default)), `${sub} → ${t.default}`).toBe(true);
    }
    expect(fs.existsSync(path.join(folder, "dist/runtime/worker-host.cjs"))).toBe(true);
    expect(fs.readFileSync(path.join(folder, "dist/engine/spinoml-engine.wasm"))).toEqual(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
  });

  it("the generated files match the registries (package-gen --check)", () => {
    const out = execFileSync(process.execPath, [path.join(repoRoot, "scripts/package-gen.mjs"), "--check"], { encoding: "utf8" });
    expect(out).toMatch(/up to date .*0 name collisions/);
  });

  it("works from a plain Node process; importing it starts no thread", () => {
    const script = `
      // "CloseReq": a file that Node.js has read and is closing (the script itself, on Node 22.12).
      const active = () => process.getActiveResourcesInfo().filter((x) => x !== "CloseReq").length;
      const before = active();
      const m = await import(${JSON.stringify(pathToFileURL(path.join(folder, "dist/index.js")).href)});
      const p = await import(${JSON.stringify(pathToFileURL(path.join(folder, "dist/preprocessing/scaling.js")).href)});
      const idle = active() === before;
      await m.SpinoML.ready();
      const v = m.SpinoML.version;
      const ridge = new m.Ridge({ alpha: 2 });
      await m.SpinoML.close();
      console.log(JSON.stringify({ idle, identity: v.engineIdentity, alpha: ridge.params.alpha, scaling: Object.keys(p).sort() }));`;
    const out = JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8" }).trim()) as { idle: boolean; identity: string; alpha: number; scaling: string[] };
    expect(out.idle).toBe(true);
    expect(out.identity).toMatch(/^spinoml-wasm-cpu/);
    expect(out.alpha).toBe(2);
    expect(out.scaling).toEqual(["scaleRobust", "scaleStandard"]);
  });

  it("require() gives the same package, from every subpath", () => {
    const script = `
      const { createRequire } = require("node:module");
      const r = createRequire(${JSON.stringify(path.join(folder, "index.cjs"))});
      const out = {};
      for (const s of ${JSON.stringify(Object.keys(pkg.exports).map((k) => k.replace(/^\./, "spinoml")))}) out[s] = Object.keys(r(s)).length;
      const { Dataset, Ridge } = r("spinoml/data") && r("spinoml");
      Dataset.tutorial().then((d) => new Ridge().train("area_mean", d, { features: { include: ["radius_mean"] } })).then((t) => console.log(JSON.stringify({ out, same: r("spinoml/data").Dataset === Dataset, task: t.task })));`;
    const got = JSON.parse(execFileSync(process.execPath, ["-e", script], { encoding: "utf8", cwd: folder, stdio: ["ignore", "pipe", "ignore"] }).trim()) as { out: Record<string, number>; same: boolean; task: string };
    expect(Object.values(got.out).every((n) => n > 0)).toBe(true);
    expect(got).toMatchObject({ same: true, task: "regression" });
  });

  it("importing loads neither ECharts nor math.js; spinoml/data loads no model class and no chart", () => {
    const seen = (sub: string) => {
      const files = new Set<string>();
      const visit = (f: string) => {
        if (files.has(f)) return;
        files.add(f);
        for (const m of fs.readFileSync(f, "utf8").matchAll(/^(?:import|export)\b[^;"]*"([^"]+)";$/gm)) {
          if (m[1]!.startsWith(".")) visit(path.resolve(path.dirname(f), m[1]!));
          else files.add(m[1]!);
        }
      };
      visit(path.join(folder, "dist", sub));
      return files;
    };
    expect([...seen("index.js")].filter((f) => !path.isAbsolute(f) && !f.startsWith("node:"))).toEqual(["papaparse"]);
    const text = [...seen("data/index.js")].filter((f) => path.isAbsolute(f)).map((f) => fs.readFileSync(f, "utf8")).join("\n");
    expect(text).not.toMatch(/class RandomForestClassifier/);
  });

  it("an application bundled into one file works alone (esbuild, import and require), in a folder without node_modules", async () => {
    const { build } = await import("esbuild");
    const dir = tmpDir("bundled");
    for (const format of ["esm", "cjs"] as const) {
      const outfile = path.join(dir, `app-${format}.${format === "esm" ? "mjs" : "cjs"}`);
      await build({
        stdin: {
          contents: `import { Chart, Dataset, LogisticRegression } from "spinoml"; import { expression } from "spinoml/preprocessing";
            const main = async () => {
              const d = (await Dataset.tutorial()).setTarget("diagnosis");
              const e = await expression(d, { name: "ratio", formula: "[area_mean] / [radius_mean]" });
              const r = await new LogisticRegression().train("diagnosis", e);
              const c = await Chart.create("roc", { result: r });
              console.log(JSON.stringify({ n: r.features.length, svg: c.toSvg().startsWith("<svg") }));
            }; main();`,
          resolveDir: folder,
        },
        bundle: true, platform: "node", format, outfile, logLevel: "error", logOverride: { "empty-import-meta": "silent" },
        ...(format === "esm" ? { banner: { js: 'import { createRequire as __cr } from "node:module"; const require = __cr(import.meta.url);' } } : {}),
      });
      expect(JSON.parse(execFileSync(process.execPath, [outfile], { encoding: "utf8", cwd: dir }).trim()), format).toEqual({ n: 31, svg: true });
    }
  });

  it("enginePath and workerPath: the package's files; a missing one says what to do", async () => {
    SpinoML.configure({ enginePath: path.join(folder, "dist/engine/spinoml-engine.wasm"), workerPath: path.join(folder, "dist/runtime/worker-host.cjs"), workers: 1 });
    await SpinoML.ready();
    SpinoML.configure({ enginePath: "/no/engine.wasm" });
    await expect(SpinoML.ready()).rejects.toThrow(/\/no\/engine\.wasm.*SpinoML\.configure.*bundlers/);
    SpinoML.configure({ enginePath: null, workerPath: "/no/worker.cjs" });
    await expect(SpinoML.ready()).rejects.toThrow(/worker program could not be read/);
    SpinoML.configure({ workerPath: null });
    await SpinoML.ready();
    await SpinoML.close();
  });

  it("a program that ran computations exits by itself, without SpinoML.close() (idle workers keep nothing alive)", () => {
    const script = `
      const data = await import(${JSON.stringify(pathToFileURL(path.join(folder, "dist/data/index.js")).href)});
      const models = await import(${JSON.stringify(pathToFileURL(path.join(folder, "dist/models/index.js")).href)});
      const dataset = (await data.Dataset.tutorial()).setTarget("diagnosis");
      const script = new data.DataScript("T");
      script.add("scale_minmax", { columns: { rules: [{ by: "type", types: ["numeric"] }] } });
      const scaled = await script.run(dataset);
      const result = await new models.LogisticRegression().train("diagnosis", scaled);
      console.log(result.task);`;
    const started = Date.now();
    const out = execFileSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8", timeout: 60_000 }).trim();
    expect(out).toBe("binary");
    expect(Date.now() - started).toBeLessThan(60_000);
  });

});
