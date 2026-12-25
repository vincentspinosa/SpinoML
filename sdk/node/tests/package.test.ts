/**
 * The package (SDK Implementation, Step 4 A–B): the build gives every "exports" subpath, the bin,
 * the worker and the engine; the generated files are up to date; the built package works from
 * a plain Node process (no test runner), and importing it starts nothing.
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { repoRoot } from "./helpers";

const sdk = path.join(repoRoot, "sdk/node");
const pkg = JSON.parse(fs.readFileSync(path.join(sdk, "package.json"), "utf8")) as { name: string; type: string; exports: Record<string, string | { types: string; import: string }>; bin: Record<string, string>; dependencies: Record<string, string> };

describe("package", () => {
  it("name, ESM, the pinned dependencies of the website", () => {
    const root = JSON.parse(fs.readFileSync(path.join(repoRoot, "package.json"), "utf8")) as { dependencies: Record<string, string> };
    expect(pkg.name).toBe("spinoml");
    expect(pkg.type).toBe("module");
    for (const d of ["echarts", "papaparse", "mathjs"]) expect(pkg.dependencies[d], d).toBe(root.dependencies[d]);
  });

  it("every exports subpath, the bin, the worker and the engine are built", () => {
    for (const [sub, t] of Object.entries(pkg.exports)) {
      if (typeof t === "string") continue;
      expect(fs.existsSync(path.join(sdk, t.import)), `${sub} → ${t.import}`).toBe(true);
    }
    expect(fs.existsSync(path.join(sdk, pkg.bin.spinoml!))).toBe(true);
    expect(fs.existsSync(path.join(sdk, "dist/runtime/worker-host.js"))).toBe(true);
    expect(fs.readFileSync(path.join(sdk, "dist/engine/spinoml-engine.wasm"))).toEqual(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
  });

  it("the generated files match the registries (sdk-gen --check)", () => {
    const out = execFileSync(process.execPath, [path.join(repoRoot, "scripts/sdk-gen.mjs"), "--check"], { encoding: "utf8" });
    expect(out).toMatch(/up to date .*0 name collisions/);
  });

  it("works from a plain Node process; importing it starts no thread", () => {
    const script = `
      const before = process.getActiveResourcesInfo().length;
      const m = await import(${JSON.stringify(path.join(sdk, "dist/index.js"))});
      const p = await import(${JSON.stringify(path.join(sdk, "dist/preprocessing/scaling.js"))});
      const idle = process.getActiveResourcesInfo().length === before;
      await m.SpinoML.ready();
      const v = m.SpinoML.version;
      const ridge = new m.Ridge({ alpha: 2 });
      await m.SpinoML.close();
      console.log(JSON.stringify({ idle, identity: v.engine_identity, alpha: ridge.params.alpha, scaling: Object.keys(p).sort() }));`;
    const out = JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8" }).trim()) as { idle: boolean; identity: string; alpha: number; scaling: string[] };
    expect(out.idle).toBe(true);
    expect(out.identity).toMatch(/^spinoml-wasm-cpu/);
    expect(out.alpha).toBe(2);
    expect(out.scaling).toEqual(["scaleDecimal", "scaleMaxabs", "scalePareto", "scaleRobust", "scaleStandard"]);
    expect(execFileSync(process.execPath, [path.join(sdk, "dist/cli/main.js"), "--version"], { encoding: "utf8" })).toMatch(/^spinoml \d+\.\d+\.\d+/);
  });

  it("a program that ran computations exits by itself, without SpinoML.close() (idle workers keep nothing alive)", () => {
    const script = `
      const data = await import(${JSON.stringify(path.join(sdk, "dist/data/index.js"))});
      const models = await import(${JSON.stringify(path.join(sdk, "dist/models/index.js"))});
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

  it("the bin entry is one npm 11 keeps: a plain relative path (\"./dist/…\" is removed at publish)", () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(sdk, "package.json"), "utf8")) as { bin: Record<string, string> };
    expect(pkg.bin).toEqual({ spinoml: "dist/cli/main.js" });
    expect(fs.existsSync(path.join(sdk, pkg.bin.spinoml!))).toBe(true);
  });
});
