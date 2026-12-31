#!/usr/bin/env node
/**
 * How the built package behaves inside an application: import time, first prediction, one row,
 * 569 rows, 50 simultaneous predictions. Compare only numbers measured on the same machine.
 *
 *   npm run package:build                                   # first: it measures the built package
 *   node scripts/bench-integration.mjs [--json out.json] [--package <folder of the package>]
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const arg = (name) => {
  const i = process.argv.indexOf(name);
  return i < 0 ? null : process.argv[i + 1];
};
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkgDir = path.resolve(arg("--package") ?? path.join(root, "package"));
const entry = (sub) => pathToFileURL(path.join(pkgDir, "dist", sub)).href;
if (!fs.existsSync(path.join(pkgDir, "dist/index.js"))) {
  console.error("bench: the package is not built (npm run package:build).");
  process.exit(1);
}

const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const ms = (x) => Number(x.toFixed(2));
const results = {};
const add = (name, value) => {
  results[name] = ms(value);
  console.log(`${name.padEnd(56)} ${String(ms(value)).padStart(9)} ms`);
};

// Import: each in a new process, median of 7.
for (const sub of ["index.js", "data/index.js", "models/index.js", "charts/index.js", "preprocessing/index.js"]) {
  const code = `const t=performance.now();await import(${JSON.stringify(entry(sub))});process.stdout.write(String(performance.now()-t));process.exit(0)`;
  add(`import ${sub}`, median(Array.from({ length: 7 }, () => Number(execFileSync(process.execPath, ["--input-type=module", "-e", code], { encoding: "utf8" })))));
}

const { Dataset, Model, LogisticRegression, RandomForestClassifier, SpinoML } = await import(entry("index.js"));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-bench-"));
try {
  const data = (await Dataset.tutorial()).setTarget("diagnosis");
  const csv = path.join(tmp, "all.csv");
  await data.toCsv(csv);
  const lines = fs.readFileSync(csv, "utf8").split(/\r?\n/);
  const oneRow = `${lines[0]}\n${lines[1]}\n`;
  const all = await Dataset.load(csv);
  for (const Algorithm of [LogisticRegression, RandomForestClassifier]) {
    const file = path.join(tmp, "model.json");
    await (await new Algorithm().train("diagnosis", data)).model.save(file);
    await SpinoML.close(); // a new server: no worker started yet
    const model = await Model.load(file);
    const timed = async (n, run) => {
      const out = [];
      for (let i = 0; i < n; i++) {
        const t = performance.now();
        await run();
        out.push(performance.now() - t);
      }
      return out;
    };
    const predictOne = async () => model.predict(await Dataset.fromText(oneRow, { name: "row" }));
    const label = Algorithm.name;
    add(`${label}: first prediction`, (await timed(1, predictOne))[0]);
    add(`${label}: 1 row (median of 200)`, median(await timed(200, predictOne)));
    add(`${label}: 569 rows (median of 20)`, median(await timed(20, () => model.predict(all))));
    const t = performance.now();
    await Promise.all(Array.from({ length: 50 }, () => model.predict(all)));
    add(`${label}: 50 simultaneous predictions of 569 rows`, performance.now() - t);
    //  rows from memory, checks skipped, a model sent in advance.
    if (!model.warmUp) continue;
    const quick = { extrapolation: false, metrics: false };
    const rows = all.rows();
    add(`${label}: 1 row from memory, checks skipped (median of 200)`, median(await timed(200, () => model.predict(rows[0], quick))));
    const u = performance.now();
    await Promise.all(Array.from({ length: 50 }, () => model.predict(all, quick)));
    add(`${label}: 50 simultaneous, 569 rows, checks skipped`, performance.now() - u);
    const v = performance.now();
    await Promise.all(Array.from({ length: 50 }, () => model.predict(rows, quick)));
    add(`${label}: 50 simultaneous, 569 rows from memory, checks skipped`, performance.now() - v);
    await SpinoML.close();
    const again = await Model.load(file);
    await again.warmUp();
    add(`${label}: first prediction after warmUp()`, (await timed(1, () => again.predict(rows[0], quick)))[0]);
  }
} finally {
  await SpinoML.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}
const machine = { node: process.version, platform: `${process.platform}-${process.arch}`, cpus: os.cpus().length };
console.log(`\n${machine.node}, ${machine.platform}, ${machine.cpus} cores`);
if (arg("--json")) fs.writeFileSync(arg("--json"), `${JSON.stringify({ machine, results }, null, 1)}\n`);
