#!/usr/bin/env node
/**
 * Checks the sizes written in the Documentation ("How much data", website/docs/en/integrate/performance.md): each table
 * is read, prepared and used by the built package, in a program of its own, with the default settings of Node.js.
 * A size that does not pass is tried again with fewer rows, to find the one that passes.
 *
 *   npm run package:build && npm run limits              everything (about 15 minutes, 1 GB of free disk)
 *   npm run limits -- --only read,forest --part 0.1      some of them, on a tenth of the rows
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

/** What the Documentation says. */
export const SIZES = {
  read: { rows: 5_000_000, columns: 10, what: "Dataset.load" },
  linear: { rows: 2_500_000, columns: 10, what: "a script, then LinearRegression" },
  logistic: { rows: 2_500_000, columns: 10, what: "a script, then LogisticRegression" },
  wide: { rows: 250_000, columns: 100, what: "LinearRegression" },
  fix: { rows: 1_000_000, columns: 10, what: "fixData" },
  forest: { rows: 400_000, columns: 10, what: "a script, then RandomForestClassifier, 100 trees without maxDepth, and its file" },
};

const self = fileURLToPath(import.meta.url);
const root = path.resolve(path.dirname(self), "..");
const option = (name) => (process.argv.includes(name) ? process.argv[process.argv.indexOf(name) + 1] : undefined);

/** A table as applications have them: numbers, whole numbers, missing values, a category, yes/no, a date. */
function writeTable(file, rows, columns) {
  let seed = 7;
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const two = (n) => String(1 + Math.floor(random() * n)).padStart(2, "0");
  const cities = ["Paris", "Lyon", "Marseille", "Saint-Etienne", "Brest"];
  const mixed = columns === 10;
  const out = fs.openSync(file, "w");
  let lines = [mixed ? "price,size,ratio,income,account,age,city,active,signup,score" : Array.from({ length: columns }, (_, j) => (j ? `x${j}` : "price")).join(",")];
  for (let i = 0; i < rows; i++) {
    if (mixed) {
      const [a, b, c, age] = [random(), random(), random(), Math.floor(18 + random() * 70)];
      const active = 3 * a - 2 * b + (c > 0.6 ? 1.5 : 0) + age / 50 - 2 + (random() + random() + random() - 1.5) * 1.2 > 0;
      const income = random() < 0.1 ? "" : (random() * 9000).toFixed(2);
      lines.push(`${(a * 1000).toFixed(3)},${(b * 1000).toFixed(3)},${(c * 1000).toFixed(3)},${income},${Math.floor(random() * 9e8)},${age},${cities[Math.floor(random() * 5)]},${active ? "yes" : "no"},202${Math.floor(random() * 5)}-${two(12)}-${two(28)},${(random() * 1000).toFixed(3)}`);
    } else lines.push(Array.from({ length: columns }, () => (random() * 1000).toFixed(3)).join(","));
    if (lines.length === 10_000) fs.writeSync(out, `${lines.splice(0).join("\n")}\n`);
  }
  if (lines.length) fs.writeSync(out, `${lines.join("\n")}\n`);
  fs.closeSync(out);
}

/** In the program of one check. */
async function check(name, file) {
  const { Dataset, DataScript, LinearRegression, LogisticRegression, RandomForestClassifier, fixData } = await import(pathToFileURL(path.join(root, "package/dist/index.js")).href);
  const script = () => new DataScript().add("impute_simple", { columns: ["income"], strategy: "median" }).add("one_hot", { columns: ["city"] }).add("drop_columns", { columns: ["signup"] });
  const works = {
    read: () => {},
    linear: (d) => new LinearRegression().train("price", d, { script: script() }),
    logistic: (d) => new LogisticRegression().train("active", d, { script: script() }),
    wide: (d) => new LinearRegression().train("price", d),
    fix: (d) => fixData(d, null, { into: "new" }),
    forest: async (d) => (await new RandomForestClassifier().train("active", d, { script: script() })).model.save(path.join(path.dirname(file), "model.json")),
  };
  const since = (t) => `${Math.round((performance.now() - t) / 1000)} s`;
  let said = "";
  try {
    const t = performance.now();
    const data = await Dataset.load(file);
    said = `read in ${since(t)}`;
    const u = performance.now();
    await works[name](data);
    if (name !== "read") said += `, done in ${since(u)}`;
    console.log(JSON.stringify({ ok: true, said: `${said}, ${(process.resourceUsage().maxRSS / 1024 ** 2).toFixed(1)} GB of memory at most` }));
  } catch (error) {
    console.log(JSON.stringify({ ok: false, said: `${said ? `${said}, then ` : ""}${error.name}: ${error.message}` }));
  }
  process.exit(0);
}

function main() {
  if (!fs.existsSync(path.join(root, "package/dist/index.js"))) throw new Error("The package is not built: npm run asbuild && npm run package:build.");
  const only = option("--only")?.split(",");
  const part = Number(option("--part") ?? 1);
  const gb = (bytes) => `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  const env = { ...process.env };
  delete env.NODE_OPTIONS;
  const allowed = spawnSync(process.execPath, ["-p", "v8.getHeapStatistics().heap_size_limit"], { env, encoding: "utf8" });
  console.log(`${process.platform} ${process.arch}, Node.js ${process.version}, ${gb(os.totalmem())} of memory, of which Node.js allows ${gb(Number(allowed.stdout))}.\n`);
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-limits-"));
  let wrong = 0;
  try {
    for (const [name, size] of Object.entries(SIZES)) {
      if (only && !only.includes(name)) continue;
      for (let rows = Math.round(size.rows * part), first = true; rows > 1000; rows = Math.round(rows * 0.85), first = false) {
        const file = path.join(folder, "table.csv");
        writeTable(file, rows, size.columns);
        const bytes = fs.statSync(file).size;
        const run = spawnSync(process.execPath, [self, "--check", name, file], { env, encoding: "utf8" });
        for (const f of fs.readdirSync(folder)) fs.rmSync(path.join(folder, f));
        const answer = run.stdout.startsWith("{") ? JSON.parse(run.stdout) : { ok: false, said: `THE PROGRAM STOPPED (${run.status ?? run.signal}): ${run.stderr.split("\n").find((l) => /FATAL|Error/.test(l)) ?? ""}` };
        console.log(`${answer.ok ? "✅" : "❌"} ${size.what}: ${rows.toLocaleString("en")} rows x ${size.columns} columns (${Math.round(bytes / 1e6)} MB): ${answer.said}`);
        if (answer.ok) break;
        if (first) wrong++;
      }
    }
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
  console.log(wrong ? `\n${wrong} of the sizes of the Documentation do not pass on this computer.` : "\nThe sizes of the Documentation pass on this computer.");
  process.exitCode = wrong ? 1 : 0;
}

if (process.argv[2] === "--check") await check(process.argv[3], process.argv[4]);
else if (process.argv[1] && fs.realpathSync(process.argv[1]) === fs.realpathSync(self)) main();
