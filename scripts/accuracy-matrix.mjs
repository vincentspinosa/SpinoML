#!/usr/bin/env node
/**
 * Rebuild validation/summary.json and the traceability matrix from the records of the last full
 * run (validation/raw), without running the tests again, then run the gate.
 * (Proving scientific accuracy.) Usage: npm run accuracy:matrix
 */
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const vitest = path.join(root, "node_modules/vitest/vitest.mjs");
const env = { ...process.env, SPINOML_VALIDATION_DIR: path.join(root, "validation/raw") };
const s = spawnSync(process.execPath, [vitest, "run", "--config", "vitest.tools.config.ts", "tests/validation/summary.gen.ts"], { cwd: root, env, stdio: "inherit" });
if (s.status !== 0) process.exit(s.status ?? 1);
const g = spawnSync(process.execPath, [vitest, "run", "tests/accuracy/gate.test.ts"], { cwd: root, env: process.env, stdio: "inherit" });
process.exit(g.status ?? 1);
