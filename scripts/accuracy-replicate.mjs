#!/usr/bin/env node
/**
 * Replication check (Proving scientific accuracy §7.3): compares this machine's accuracy run with the published
 * expected outputs, validation/replication.json (written by `npm run accuracy:report`).
 *
 *   npm run asbuild && npm run accuracy && npm run accuracy:replicate
 *   npm run accuracy:replicate -- --expected <file>    another release's expected outputs
 *
 * Exit code 0 when every required check holds. The reference outputs (tests/accuracy/golden) are reported, not
 * required: regenerated on another CPU or BLAS they may differ in the last bits, which the tests' tolerances allow.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const arg = (name) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : null; };
const sha256 = (buf) => crypto.createHash("sha256").update(buf).digest("hex");
const readJson = (p) => (fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null);

const expectedPath = path.resolve(arg("--expected") ?? path.join(root, "validation/replication.json"));
const expected = readJson(expectedPath);
const summary = readJson(path.join(root, "validation/summary.json"));
if (!expected) { console.error(`No expected outputs at ${expectedPath}.`); process.exit(2); }
if (!summary) { console.error("validation/summary.json is missing: run `npm run accuracy` first."); process.exit(2); }

const results = [];
const check = (name, ok, detail, required = true) => results.push({ name, ok, detail, required });

// 1. The engine compiled here is the published engine.
const wasm = path.join(root, "build/spinoml-engine.wasm");
const engine = fs.existsSync(wasm) ? sha256(fs.readFileSync(wasm)) : null;
check("Engine compiled from the source has the published hash", engine === expected.engineSha256, engine ? `${engine.slice(0, 16)}… (expected ${String(expected.engineSha256).slice(0, 16)}…)` : "build/spinoml-engine.wasm missing: npm run asbuild");

// 2. The reference datasets are the published ones.
const corpusDir = path.join(root, "tests/accuracy/corpus");
const badCorpus = Object.entries(expected.corpus ?? {}).filter(([f, h]) => !fs.existsSync(path.join(corpusDir, f)) || sha256(fs.readFileSync(path.join(corpusDir, f))) !== h).map(([f]) => f);
check("Reference datasets have the published hashes", badCorpus.length === 0, badCorpus.length ? `different: ${badCorpus.join(", ")}` : `${Object.keys(expected.corpus ?? {}).length} datasets identical`);

// 3. The run: no failure, every item with its published status.
const AREAS = [["algorithms", "algorithm"], ["operations", "operation"], ["metrics", "metric"], ["charts", "chart"], ["annex", "annex"]];
const statuses = Object.fromEntries(AREAS.flatMap(([k, a]) => (summary[k] ?? []).map((i) => [`${a}:${i.id}`, i.status])));
check("No failing test", summary.totals.failed === 0, `${summary.totals.passed} passed, ${summary.totals.failed} failed`);
check("No reference that could not run", summary.totals.referenceUnavailable === 0, `${summary.totals.referenceUnavailable} could not run (missing Python packages?)`);
const changed = Object.entries(expected.statuses ?? {}).filter(([k, s]) => statuses[k] !== s).map(([k, s]) => `${k}: ${statuses[k] ?? "missing"} (expected ${s})`);
const added = Object.keys(statuses).filter((k) => !(k in (expected.statuses ?? {})));
check("Every item has its published status", changed.length === 0, changed.length ? changed.slice(0, 10).join("; ") + (changed.length > 10 ? ` … and ${changed.length - 10} more` : "") : `${Object.keys(expected.statuses ?? {}).length} items as published${added.length ? ` (+${added.length} new items)` : ""}`);

// 4. The shipped engine in this machine's browsers (when npm run accuracy:browsers has run).
const platDir = path.join(root, "validation/platform");
const plats = fs.existsSync(platDir) ? fs.readdirSync(platDir).filter((f) => f.endsWith(".json")).map((f) => ({ f, ...readJson(path.join(platDir, f)) })) : [];
if (plats.length && expected.probeDigest) {
  const bad = plats.filter((p) => p.sha256 !== expected.probeDigest || !p.identical);
  check("Shipped engine gives the published results in the browsers", bad.length === 0, bad.length ? `different: ${bad.map((p) => p.f).join(", ")}` : `${plats.map((p) => p.f.replace(/\.json$/, "")).join(", ")}`);
} else check("Shipped engine gives the published results in the browsers", null, plats.length ? "no published digest to compare with" : "not run here (npm run build && npm run accuracy:browsers)", false);

// 5. Informational: the reference outputs recorded from Python.
const goldenDir = path.join(root, "tests/accuracy/golden");
const diffGolden = Object.entries(expected.golden ?? {}).filter(([f, h]) => !fs.existsSync(path.join(goldenDir, f)) || sha256(fs.readFileSync(path.join(goldenDir, f))) !== h).map(([f]) => f);
check("Reference outputs (tests/accuracy/golden) identical", diffGolden.length === 0, diffGolden.length ? `${diffGolden.length} files differ (re-recorded here? the comparisons above use tolerances)` : `${Object.keys(expected.golden ?? {}).length} files identical`, false);

for (const r of results) console.log(`${r.ok === true ? "✓" : r.ok === false ? (r.required ? "✗" : "!") : "·"} ${r.name}: ${r.detail}`);
const failed = results.filter((r) => r.required && r.ok !== true);
console.log(failed.length ? `\nReplication FAILED (${failed.length} check${failed.length > 1 ? "s" : ""}), against ${path.relative(root, expectedPath)} (SpinoML ${expected.appVersion}, commit ${expected.gitCommit ?? "—"}).` : `\nReplication OK against ${path.relative(root, expectedPath)} (SpinoML ${expected.appVersion}, commit ${expected.gitCommit ?? "—"}).`);
process.exit(failed.length ? 1 : 0);
