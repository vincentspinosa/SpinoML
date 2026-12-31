/**
 * No network: every example (A–F) run
 * with the network blocked — net / tls / http(s) / dns / dgram / fetch / WebSocket throw, in the
 * main thread and in the worker threads (`--import` is passed on to them) — and still work.
 */
import { describe, expect, it } from "vitest";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { repoRoot } from "./helpers";
import { tmpDir } from "./data-helpers";

const pkg = path.join(repoRoot, "package");
const block = path.join(pkg, "tests/no-network/block.mjs");
const run = (args: string[]) => spawnSync(process.execPath, ["--import", pathToFileURL(block).href, ...args], { cwd: pkg, encoding: "utf8", timeout: 170_000 });

describe("no network", () => {
  it("the blocker works (a fetch is refused and reported), in a worker thread too", () => {
    const probe = path.join(tmpDir("no-network-probe"), "probe.mjs");
    // A worker thread started as the package starts its workers (an ES module file, the process's execArgv).
    fs.writeFileSync(probe, 'import { Worker } from "node:worker_threads"; try { await fetch("https://example.com"); } catch {} const w = new Worker(new URL("data:text/javascript,import http from \'node:http\'; try { http.get(\'http://x\'); } catch {}"), { execArgv: process.execArgv }); await new Promise((r) => w.on("exit", r));\n');
    const r = run([probe]);
    expect(r.stderr).toContain("SPINOML-NETWORK-ATTEMPT fetch");
    expect(r.stderr).toContain("SPINOML-NETWORK-ATTEMPT http.request");
  });

  for (const ex of ["a-run-script", "b-load-inspect", "c-print", "d-direct-preprocessing", "e-several-datasets", "f-train"]) {
    it(`example ${ex}`, () => {
      const r = run([path.join(pkg, "examples", `${ex}.mjs`)]);
      expect(r.status, r.stderr).toBe(0);
      expect(r.stderr).not.toContain("SPINOML-NETWORK-ATTEMPT");
    });
  }

});
