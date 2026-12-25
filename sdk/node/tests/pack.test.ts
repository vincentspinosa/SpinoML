/**
 * Package hygiene (SDK Implementation, Step 13, B T2): `npm pack --dry-run` holds only dist/**,
 * README.md, CHANGELOG.md, LICENSE, THIRD_PARTY_NOTICES.md and package.json — no source maps, no website UI, no
 * bundled ECharts. The size is printed (and recorded in the step's notes).
 */
import { describe, expect, it } from "vitest";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { repoRoot } from "./helpers";

const pkg = path.join(repoRoot, "sdk/node");
const npm = process.platform === "win32" ? "npm.cmd" : "npm";

describe("npm pack", () => {
  it("only the built package and its notices", () => {
    const out = execFileSync(npm, ["pack", "--dry-run", "--json", "--ignore-scripts"], { cwd: pkg, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
    const info = (JSON.parse(out) as Array<{ size: number; unpackedSize: number; files: Array<{ path: string }> }>)[0]!;
    const files = info.files.map((f) => f.path.replace(/\\/g, "/"));
    const top = new Set(["README.md", "CHANGELOG.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "package.json"]);
    expect(files.filter((f) => !f.startsWith("dist/") && !top.has(f))).toEqual([]);
    expect(files.filter((f) => f.endsWith(".map"))).toEqual([]);
    expect(files.filter((f) => /(^|\/)ui\//.test(f))).toEqual([]);
    for (const need of ["LICENSE", "CHANGELOG.md", "THIRD_PARTY_NOTICES.md", "package.json", "dist/index.js", "dist/cli/main.js", "dist/runtime/worker-host.js", "dist/engine/spinoml-engine.wasm", "dist/assets/palette.css"]) expect(files, need).toContain(need);
    // ECharts is a dependency, never bundled.
    for (const f of files.filter((x) => x.endsWith(".js"))) expect(fs.readFileSync(path.join(pkg, f), "utf8"), f).not.toMatch(/Licensed to the Apache Software Foundation|zrender\/lib/);
    console.log(`npm pack: ${files.length} files, ${(info.size / 1024).toFixed(1)} kB packed, ${(info.unpackedSize / 1024).toFixed(1)} kB unpacked`);
  });
});
