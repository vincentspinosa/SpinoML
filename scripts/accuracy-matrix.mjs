#!/usr/bin/env node
/**
 * Rebuild validation/summary.json and the traceability matrix from the records of the last full
 * run (validation/raw), without running the tests again, then run the gate.
 * (Proving scientific accuracy §1.) Usage: npm run accuracy:matrix
 */
import { spawnSync } from "node:child_process";
import path from "node:path";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const vitest = path.join(root, "node_modules/.bin/vitest");
const env = { ...process.env, SPINOML_VALIDATION_DIR: path.join(root, "validation/raw"), SPINOML_BUILD_SUMMARY: "1" };
const s = spawnSync(vitest, ["run", "tests/validation/summary.gen.test.ts"], { cwd: root, env, stdio: "inherit" });
if (s.status !== 0) process.exit(s.status ?? 1);
const g = spawnSync(vitest, ["run", "tests/accuracy/gate.test.ts"], { cwd: root, env: process.env, stdio: "inherit" });
process.exit(g.status ?? 1);
