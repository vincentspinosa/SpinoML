#!/usr/bin/env node
/**
 * Accuracy runner (Proving scientific accuracy): one command for all tests, one engine, one
 * component (one model / one preprocessing category or operation / one annex component), or one
 * test. Every run writes parity records; a full run also rebuilds validation/summary.json and the
 * traceability matrix (validation/matrix.{json,md}) and then runs the gate (tests/accuracy/gate).
 *
 *   npm run accuracy                                              # everything
 *   npm run accuracy -- --engine preprocessing|models|predictions|visualization
 *   npm run accuracy -- --engine preprocessing --component normalization   # or scale_minmax
 *   npm run accuracy -- --engine models --component mlp                    # or ridge, prng, mlp-optimizer…
 *   npm run accuracy -- --test tests/accuracy/preprocessing/normalization/scale_minmax.test.ts -t "on reg_medium"
 *   npm run accuracy -- --list --engine models --component mlp             # show the selection only
 *
 * Options: --python <path to python3> (the reference environment; default: $SPINOML_PYTHON, else the
 * .venv folder of the repository, else python3 on PATH; a run stops at once when a library is missing), --batches <n> (split a run into n sequential batches to bound memory),
 * --batch <i>/<n> (run only batch i of n — CI shards or short sessions; batch 1 starts a fresh
 * record folder, the summary is built after batch n), --no-summary, --golden (use the golden
 * reference outputs of tests/accuracy/golden/ instead of running Python), --write-golden (run Python
 * and rewrite the golden outputs; use it on a full run).
 * A suite is selected by its folder and file name (tests/accuracy/<engine>/<component>/…), and by
 * the further engines and components tests/accuracy/components.json lists for suites that cover more.
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ENGINES = ["preprocessing", "models", "predictions", "visualization"];

function args(argv) {
  const o = { engine: null, component: null, test: null, name: null, python: process.env.SPINOML_PYTHON ?? null, batches: 1, only: null, list: false, summary: true, golden: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      const v = argv[++i];
      if (v === undefined) fail(`${a} needs a value`);
      return v;
    };
    if (a === "--engine") o.engine = next();
    else if (a === "--component") o.component = next();
    else if (a === "--test") o.test = next();
    else if (a === "-t" || a === "--name") o.name = next();
    else if (a === "--python") o.python = next();
    else if (a === "--batches") o.batches = Math.max(1, Number(next()) || 1);
    else if (a === "--batch") {
      const m = /^(\d+)\/(\d+)$/.exec(next());
      if (!m || +m[1] < 1 || +m[1] > +m[2]) fail("--batch takes i/n with 1 ≤ i ≤ n");
      o.only = +m[1];
      o.batches = +m[2];
    } else if (a === "--list") o.list = true;
    else if (a === "--no-summary") o.summary = false;
    else if (a === "--golden") o.golden = "use";
    else if (a === "--write-golden") o.golden = "write";
    else if (a === "--help" || a === "-h") {
      console.log(fs.readFileSync(new URL(import.meta.url), "utf8").split("*/")[0]);
      process.exit(0);
    } else fail(`unknown argument ${a}`);
  }
  if (o.engine && !ENGINES.includes(o.engine)) fail(`--engine must be one of ${ENGINES.join(", ")}`);
  if (o.component && !o.engine) fail("--component needs --engine");
  return o;
}

function fail(msg) {
  console.error(`accuracy: ${msg}`);
  process.exit(2);
}

function walk(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(dir, e.name)) : [path.join(dir, e.name)]));
}

const rel = (f) => path.relative(root, f).split(path.sep).join("/");

/** Engine and components of a file under tests/accuracy/<engine>/<component>/[…/]<name>.test.ts. */
function placeOf(file) {
  const parts = rel(file).split("/").slice(2); // after tests/accuracy
  if (parts.length < 2 || !ENGINES.includes(parts[0])) return null;
  const comps = new Set();
  const dirs = parts.slice(1, -1).filter((d) => d !== "annex");
  for (const d of dirs) comps.add(d);
  comps.add(parts.at(-1).replace(/\.test\.tsx?$/, ""));
  if (!dirs.length) comps.add(parts.at(-1).replace(/\.test\.tsx?$/, ""));
  return { engine: parts[0], components: [...comps] };
}

function selection(o) {
  if (o.test) {
    const f = [o.test, path.join("tests/accuracy", o.test)].map((p) => path.resolve(root, p)).find((p) => fs.existsSync(p));
    if (!f) fail(`no test file ${o.test}`);
    return [rel(f)];
  }
  // The gate reads the matrix this run produces: it runs after the summary, not in the batches.
  const accuracy = walk(path.join(root, "tests/accuracy")).filter((f) => /\.test\.tsx?$/.test(f) && !/[\\/]gate\.test\.ts$/.test(f));
  const tags = JSON.parse(fs.readFileSync(path.join(root, "tests/accuracy/components.json"), "utf8")).suites;
  if (!o.engine) {
    const unit = walk(path.join(root, "tests/unit")).filter((f) => /\.test\.tsx?$/.test(f));
    return [...unit.map(rel), ...accuracy.map(rel), "tests/validation/divergences.test.ts"].filter((f, i, a) => a.indexOf(f) === i && fs.existsSync(path.join(root, f)));
  }
  const picked = [];
  for (const f of accuracy) {
    const p = placeOf(f);
    if (p && p.engine === o.engine && (!o.component || p.components.includes(o.component))) picked.push(rel(f));
  }
  for (const [f, eng] of Object.entries(tags)) {
    const comps = eng[o.engine];
    if (comps && (!o.component || comps.includes(o.component)) && !picked.includes(f)) picked.push(f);
  }
  if (!picked.length) fail(`no test for --engine ${o.engine}${o.component ? ` --component ${o.component}` : ""}`);
  return picked;
}

/** The Python with the reference libraries. Without them every comparison would fail and replace the last results. */
function referencePython(given) {
  const venv = [".venv/bin/python3", ".venv/Scripts/python.exe"].map((p) => path.join(root, p)).find((p) => fs.existsSync(p));
  const python = given ?? venv ?? "python3";
  const wanted = ["numpy", "scipy", "sklearn", "statsmodels", "pandas", "matplotlib", "torch", "mpmath"];
  const r = spawnSync(python, ["-c", `import importlib.util as u\nprint(" ".join(m for m in "${wanted.join(" ")}".split() if u.find_spec(m) is None))`], { encoding: "utf8" });
  const problem = r.status !== 0 ? "does not run" : r.stdout.trim() ? `has no ${r.stdout.trim().split(" ").join(", ")}` : null;
  if (problem) fail(`${python} ${problem}. The comparisons need the reference libraries:\n  python3 -m venv .venv && .venv/bin/python3 -m pip install -r tests/accuracy/requirements.lock\nor give another Python with --python <path>. Nothing was run, and the last results are kept.`);
  console.log(`accuracy: reference libraries of ${python}`);
  return python === "python3" ? null : python;
}

function run(files, o, rawDir) {
  if (!o.only || o.only === 1) fs.rmSync(rawDir, { recursive: true, force: true });
  fs.mkdirSync(rawDir, { recursive: true });
  const env = { ...process.env, SPINOML_VALIDATION_DIR: rawDir };
  if (o.golden) env.SPINOML_GOLDEN = o.golden;
  if (o.python) env.PATH = `${path.dirname(path.resolve(o.python))}${path.delimiter}${env.PATH}`;
  const vitest = path.join(root, "node_modules/vitest/vitest.mjs");
  const size = Math.ceil(files.length / o.batches);
  let ok = true;
  for (let b = 0; b < o.batches; b++) {
    if (o.only && b !== o.only - 1) continue;
    const part = files.slice(b * size, (b + 1) * size);
    if (!part.length) continue;
    if (o.batches > 1) console.log(`accuracy batch ${b + 1}/${o.batches}: ${part.length} file(s)`);
    const extra = o.name ? ["-t", o.name] : [];
    const r = spawnSync(process.execPath, [vitest, "run", ...part, ...extra, "--reporter=dot", "--reporter=json", `--outputFile.json=${path.join(rawDir, `vitest-${b}.json`)}`], { cwd: root, env, stdio: "inherit" });
    if (r.status !== 0) ok = false;
  }
  return { ok, env };
}

/** The records of a partial run, per item: what was compared and how close. */
function report(rawDir) {
  const recs = fs.readdirSync(rawDir).filter((f) => f.endsWith(".jsonl")).flatMap((f) => fs.readFileSync(path.join(rawDir, f), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)));
  if (!recs.length) {
    console.log("\naccuracy: no parity record in this selection.");
    return;
  }
  const by = new Map();
  for (const r of recs) {
    const k = r.id ? `${r.area} ${r.id}` : `${r.suite} ${r.case}`;
    const e = by.get(k) ?? { cases: new Set(), worst: 0, failed: 0 };
    e.cases.add(r.case);
    const ratio = r.maxError === null ? Infinity : r.tolerance > 0 ? r.maxError / r.tolerance : r.maxError === 0 ? 0 : Infinity;
    e.worst = Math.max(e.worst, ratio);
    if (ratio > 1) e.failed++;
    by.set(k, e);
  }
  console.log(`\naccuracy: ${recs.length} comparison(s) on ${by.size} item(s)`);
  for (const [k, e] of [...by.entries()].sort()) console.log(`  ${e.failed ? "FAIL" : "ok  "} ${k}: ${e.cases.size} case(s), worst error/tolerance ${Number.isFinite(e.worst) ? e.worst.toExponential(2) : "∞"}`);
}

const o = args(process.argv.slice(2));
const files = selection(o);
const full = !o.engine && !o.test;
if (o.list) {
  console.log(files.join("\n"));
  process.exit(0);
}
console.log(`accuracy: ${files.length} test file(s)${full ? " (full run)" : ""}`);
if (o.golden !== "use") o.python = referencePython(o.python);
const rawDir = path.join(root, full ? "validation/raw" : "validation/raw-partial");
const { ok, env } = run(files, o, rawDir);
if (o.only && o.only < o.batches) {
  console.log(`\naccuracy: batch ${o.only}/${o.batches} done; run the next batch (the summary is built after batch ${o.batches}).`);
  process.exit(ok ? 0 : 1);
}
if (!full || !o.summary) {
  report(rawDir);
  process.exit(ok ? 0 : 1);
}
const vitest = path.join(root, "node_modules/vitest/vitest.mjs");
const s = spawnSync(process.execPath, [vitest, "run", "--config", "vitest.tools.config.ts", "tests/validation/summary.gen.ts"], { cwd: root, env, stdio: "inherit" });
if (s.status !== 0) process.exit(s.status ?? 1);
const summary = JSON.parse(fs.readFileSync(path.join(root, "validation/summary.json"), "utf8"));
const matrix = JSON.parse(fs.readFileSync(path.join(root, "validation/matrix.json"), "utf8"));
console.log(`\nvalidation/summary.json: ${summary.totals.passed} passed, ${summary.totals.failed} failed, ${summary.totals.referenceUnavailable} reference unavailable, ${summary.totals.parityCases} comparison cases.`);
console.log(`validation/matrix.json: ${matrix.items.length} items — ${Object.entries(matrix.counts).map(([k, v]) => `${k} ${v}`).join(", ")}.`);
const g = spawnSync(process.execPath, [vitest, "run", "tests/accuracy/gate.test.ts"], { cwd: root, env, stdio: "inherit" });
process.exit(ok && g.status === 0 ? 0 : 1);
