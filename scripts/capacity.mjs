#!/usr/bin/env node
/**
 * Capacity benchmark (engines plan 9.2): writes validation/capacity.json and
 * src/validation/capacity-data.ts. Long (tens of minutes). Options are passed as env:
 * SPINOML_CAPACITY_SIZES, SPINOML_CAPACITY_BUDGET_MS, SPINOML_CAPACITY_ONLY (merges into the table).
 * Usage: node scripts/capacity.mjs [--only id1,id2]
 */
import { spawnSync } from "node:child_process";
import path from "node:path";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const at = process.argv.indexOf("--only");
const env = { ...process.env, SPINOML_CAPACITY: "1", ...(at > 0 ? { SPINOML_CAPACITY_ONLY: process.argv[at + 1] } : {}) };
const r = spawnSync(path.join(root, "node_modules/.bin/vitest"), ["run", "tests/validation/capacity.bench.test.ts"], { cwd: root, env, stdio: "inherit" });
process.exit(r.status ?? 1);
