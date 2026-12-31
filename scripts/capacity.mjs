#!/usr/bin/env node
/**
 * Capacity benchmark: writes validation/capacity.json and
 * src/validation/capacity-data.ts. Long (tens of minutes). Options are passed as env:
 * SPINOML_CAPACITY_SIZES, SPINOML_CAPACITY_BUDGET_MS, SPINOML_CAPACITY_ONLY (merges into the table).
 * Usage: node scripts/capacity.mjs [--only id1,id2]
 */
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const at = process.argv.indexOf("--only");
const env = { ...process.env, ...(at > 0 ? { SPINOML_CAPACITY_ONLY: process.argv[at + 1] } : {}) };
const r = spawnSync(process.execPath, [path.join(root, "node_modules/vitest/vitest.mjs"), "run", "--config", "vitest.tools.config.ts", "tests/validation/capacity.bench.ts"], { cwd: root, env, stdio: "inherit" });
process.exit(r.status ?? 1);
