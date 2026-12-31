#!/usr/bin/env node
/**
 * Mutation runs (Proving scientific accuracy): passing tests prove nothing if they cannot fail.
 * Each mutant of tests/accuracy/mutants.json applies one deliberate fault to one source file (its `find` text,
 * which must occur exactly once, replaced by `replace`), rebuilds the engine when the file is an engine file,
 * runs the mutant's suites, then restores the file and the engine. A mutant is killed when a suite fails;
 * it survives when every suite passes; it is stillborn when the engine does not compile.
 * Results: validation/mutants.json (merged with earlier runs, so mutants can be run one at a time).
 *
 *   node scripts/accuracy-mutants.mjs --list
 *   node scripts/accuracy-mutants.mjs --only density-sd-n,r2-sign
 *   node scripts/accuracy-mutants.mjs --all
 *
 * Needs the reference environment (python3 with tests/accuracy/requirements.lock) and a built engine.
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const catalogue = JSON.parse(fs.readFileSync(path.join(root, "tests/accuracy/mutants.json"), "utf8")).mutants;
const outFile = path.join(root, "validation/mutants.json");
const args = process.argv.slice(2);
const arg = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : undefined; };

if (args.includes("--list") || !args.length) {
  for (const m of catalogue) console.log(`${m.id.padEnd(28)} ${m.kind.padEnd(36)} ${m.file}`);
  if (!args.length) console.log("\nRun with --only id,… or --all.");
  process.exit(0);
}
const wanted = args.includes("--all") ? catalogue : catalogue.filter((m) => arg("--only")?.split(",").includes(m.id));
if (!wanted.length) { console.error("No mutant selected."); process.exit(2); }

const ENGINE = ["spinoml-engine.wasm", "spinoml-engine.wat", "spinoml-engine.wasm.map", "spinoml-engine.js", "spinoml-engine.d.ts"];
const buildDir = path.join(root, "build");
const backupDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "spinoml-mutants-"));
for (const f of ENGINE) if (fs.existsSync(path.join(buildDir, f))) fs.copyFileSync(path.join(buildDir, f), path.join(backupDir, f));
const restoreEngine = () => { for (const f of ENGINE) if (fs.existsSync(path.join(backupDir, f))) fs.copyFileSync(path.join(backupDir, f), path.join(buildDir, f)); };

let current = null; // { file, original } while a mutant is applied
const restore = () => {
  if (current) { fs.writeFileSync(current.file, current.original); current = null; }
  restoreEngine();
};
for (const sig of ["SIGINT", "SIGTERM"]) process.on(sig, () => { restore(); process.exit(130); });

// Mutant runs record nothing in the validation summary (SPINOML_VALIDATION_DIR unset).
const { SPINOML_VALIDATION_DIR: _unused, ...baseEnv } = process.env;
// The reference Python, as in scripts/accuracy.mjs: the .venv folder of the repository when there is one, else python3 on PATH.
const venv = [".venv/bin", ".venv/Scripts"].map((p) => path.join(root, p)).find((p) => fs.existsSync(p));
if (venv) { const key = Object.keys(baseEnv).find((k) => k.toUpperCase() === "PATH") ?? "PATH"; baseEnv[key] = `${venv}${path.delimiter}${baseEnv[key] ?? ""}`; }
const npx = (bin, binArgs) => spawnSync(path.join(root, "node_modules/.bin", bin + (process.platform === "win32" ? ".cmd" : "")), binArgs, { cwd: root, encoding: "utf8", env: baseEnv, shell: process.platform === "win32" });
const previous = fs.existsSync(outFile) ? JSON.parse(fs.readFileSync(outFile, "utf8")) : { mutants: [] };
const results = new Map(previous.mutants.map((r) => [r.id, r]));

try {
  // Baseline: the suites must pass on the unmutated code, or a "killed" mutant would prove nothing.
  if (!args.includes("--no-baseline")) {
    const suites = [...new Set(wanted.flatMap((m) => m.suites))];
    const b = npx("vitest", ["run", ...suites]);
    if (b.status !== 0) throw new Error(`The suites fail without any mutant (${suites.join(", ")}): fix them first.\n${`${b.error?.message ?? ""}\n${b.stdout ?? ""}\n${b.stderr ?? ""}`.split("\n").filter((l) => /FAIL|Error|unavailable/.test(l)).slice(0, 10).join("\n")}`);
    console.log(`Baseline: ${suites.length} suite(s) pass unmutated.`);
  }
  for (const m of wanted) {
    const file = path.join(root, m.file);
    const original = fs.readFileSync(file, "utf8");
    const count = original.split(m.find).length - 1;
    if (count !== 1) throw new Error(`${m.id}: the text to mutate occurs ${count} times in ${m.file} (it must occur once).`);
    const t0 = Date.now();
    current = { file, original };
    fs.writeFileSync(file, original.replace(m.find, m.replace));
    let status;
    let failing = [];
    const engine = m.file.startsWith("engines/");
    const built = engine ? spawnSync("npm", ["run", "asbuild"], { cwd: root, encoding: "utf8", shell: process.platform === "win32" }) : { status: 0 };
    if (built.status !== 0) status = "stillborn";
    else {
      const r = npx("vitest", ["run", ...m.suites, "--reporter=json", "--outputFile", path.join(backupDir, "vitest.json")]);
      let report = null;
      try { report = JSON.parse(fs.readFileSync(path.join(backupDir, "vitest.json"), "utf8")); } catch { /* no report */ }
      failing = report ? report.testResults.flatMap((f) => f.assertionResults.filter((a) => a.status === "failed").map((a) => `${path.relative(root, f.name)} › ${a.title}`)) : [];
      status = r.status === 0 ? "survived" : "killed";
    }
    restore();
    // A mutant declared equivalent (no observable effect within the comparison rule) is reported apart.
    if (status === "survived" && m.equivalent) status = "equivalent";
    const rec = { id: m.id, kind: m.kind, file: m.file, suites: m.suites, status, ...(m.equivalent ? { equivalent: m.equivalent } : {}), failing: failing.slice(0, 5), seconds: Math.round((Date.now() - t0) / 100) / 10 };
    results.set(m.id, rec);
    console.log(`${m.id.padEnd(28)} ${status.padEnd(10)} ${rec.seconds}s${failing.length ? `  (${failing.length} failing: ${failing[0]})` : ""}`);
  }
} finally {
  restore();
  fs.rmSync(backupDir, { recursive: true, force: true });
}

const all = catalogue.map((m) => results.get(m.id)).filter(Boolean);
const scored = all.filter((r) => r.status === "killed" || r.status === "survived");
const summary = {
  format: "spinoml-mutation-results",
  generatedAt: new Date().toISOString(),
  note: "Proving scientific accuracy. Mutation score = killed / (killed + survived); stillborn mutants (the engine does not compile) and equivalent mutants (no effect any comparison can observe, with the reason) are left out.",
  total: catalogue.length,
  run: all.length,
  killed: scored.filter((r) => r.status === "killed").length,
  survived: scored.filter((r) => r.status === "survived").map((r) => r.id),
  equivalent: all.filter((r) => r.status === "equivalent").map((r) => r.id),
  score: scored.length ? scored.filter((r) => r.status === "killed").length / scored.length : null,
  mutants: all,
};
fs.mkdirSync(path.dirname(outFile), { recursive: true });
fs.writeFileSync(outFile, `${JSON.stringify(summary, null, 1)}\n`);
console.log(`\nMutation score: ${summary.killed} / ${scored.length} killed${summary.survived.length ? `; survived: ${summary.survived.join(", ")}` : ""} (${summary.run} of ${summary.total} mutants run).`);
process.exit(summary.survived.length ? 1 : 0);
