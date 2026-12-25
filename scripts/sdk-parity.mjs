#!/usr/bin/env node
/**
 * `npm run sdk:parity` (SDK Implementation, Step 13, A T3): the parity tests of the Node.js SDK in
 * one report — the SDK compared with No-Code's own code and with the website's exported files.
 * Runs the SDK tests that prove it (vitest, sdk/node) and prints one line per area.
 * The browser ↔ Node comparison is an e2e test: `npx playwright test tests/e2e/sdk-parity.spec.ts`.
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const AREAS = [
  ["Import / scan (No-Code's Import page)", "tests/scan-parity.test.ts"],
  ["Fix Dataset (No-Code's Fix steps)", "tests/fix.test.ts"],
  ["Preprocessing scripts (incl. the browser's script and parts)", "tests/scripts.test.ts"],
  ["The 108 operations (vs the engine's one-step run)", "tests/operations.test.ts"],
  ["Training, every algorithm (vs the shared core)", "tests/parity/training.test.ts"],
  ["Training (vs Train a Model; the browser's training files)", "tests/train.test.ts"],
  ["Training files read back (the browser's files)", "tests/files-sources.test.ts"],
  ["Prediction (vs Predict; the browser's predictions)", "tests/predict.test.ts"],
  ["Charts (vs Visualize Data)", "tests/charts.test.ts"],
];
const out = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-parity-")), "report.json");
const vitest = path.join(root, "node_modules/vitest/vitest.mjs");
const r = spawnSync(process.execPath, [vitest, "run", "--root", "sdk/node", ...AREAS.map(([, f]) => f), "--reporter=json", `--outputFile=${out}`], { cwd: root, stdio: ["ignore", "ignore", "inherit"] });
if (!fs.existsSync(out)) {
  console.error(`sdk:parity: the tests did not run (exit ${r.status}).`);
  process.exit(1);
}
const report = JSON.parse(fs.readFileSync(out, "utf8"));
let failed = 0;
console.log("SpinoML Node.js SDK — parity with No-Code\n");
for (const [label, file] of AREAS) {
  const res = report.testResults.find((t) => t.name.replace(/\\/g, "/").endsWith(file));
  const tests = res?.assertionResults ?? [];
  const pass = tests.filter((t) => t.status === "passed").length;
  const fail = tests.filter((t) => t.status === "failed");
  failed += fail.length + (res ? 0 : 1);
  console.log(`${fail.length || !res ? "✗" : "✓"} ${label}: ${pass}/${tests.length} passed${res ? "" : " (did not run)"}`);
  for (const t of fail) console.log(`    ✗ ${t.fullName}`);
}
console.log(`\n${failed ? `${failed} failure(s).` : "All parity tests pass."} Browser ↔ Node: npx playwright test tests/e2e/sdk-parity.spec.ts`);
process.exit(failed ? 1 : 0);
