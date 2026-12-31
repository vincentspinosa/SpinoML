#!/usr/bin/env node
/**
 * Runs the tutorials of examples/tutorials as a reader does: the dataset downloaded from the address
 * the page gives, the package installed from `npm pack`, `node tutorial.mjs`. What the script prints
 * must be exactly what the page shows (output.json). It needs the network, and Playwright's Chromium for
 * the page of the Next.js tutorial.
 *
 *   npm run test:tutorials [-- <tutorial>… ] [--package <file.tgz>] [--linked] [--record]
 *
 *   --linked  uses package as it was last built, without packing nor installing
 *   --record  writes what the script prints and draws in the tutorial's folder, for the page
 *
 * A tutorial with `compare.mjs` and `compare.py` is also computed with scikit-learn, from the same raw
 * file, when Python has it. One made of several files has a `run.mjs`, which starts them and gives what
 * the page shows. `tutorial.json` gives the dataset, the other npm packages, the files of the folder
 * that the reader copies and those made by another tutorial.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkgDir = path.join(root, "package");
const dir = path.join(root, "examples/tutorials");
const cache = path.join(root, "node_modules/.cache/spinoml-tutorials");
const args = process.argv.slice(2);
const flag = (name) => args.includes(name) && !!args.splice(args.indexOf(name), 1);
const [record, linked] = [flag("--record"), flag("--linked")];
const given = args.indexOf("--package");
const tarballArg = given >= 0 ? path.resolve(args.splice(given, 2)[1]) : null;
const windows = process.platform === "win32";
const npm = (cwd, ...a) => execFileSync(windows ? "npm.cmd" : "npm", a, { cwd, encoding: "utf8", shell: windows, stdio: ["ignore", "pipe", "inherit"] });
const run = (cwd, command, ...a) => execFileSync(command, a, { cwd, encoding: "utf8", timeout: 900_000 });

const setupOf = (id) => JSON.parse(fs.readFileSync(path.join(dir, id, "tutorial.json"), "utf8"));

async function dataset(d) {
  const file = path.join(cache, `${d.sha256}-${d.file}`);
  if (!fs.existsSync(file)) {
    const answer = await fetch(d.url).catch((error) => {
      throw new Error(`could not download ${d.url} (${error.cause?.message ?? error.message})`);
    });
    if (!answer.ok) throw new Error(`${d.url} answered ${answer.status}`);
    const bytes = Buffer.from(await answer.arrayBuffer());
    const sha256 = createHash("sha256").update(bytes).digest("hex");
    if (sha256 !== d.sha256) throw new Error(`${d.url} has changed: SHA-256 ${sha256}, expected ${d.sha256}`);
    fs.mkdirSync(cache, { recursive: true });
    fs.writeFileSync(file, bytes);
  }
  return { name: d.file, file };
}

/** What each part of the script prints: the parts are marked in a copy of it. */
const MARK = "\u0001";
function printed(cwd, script) {
  const marked = script.replace(/^\/\/ #region (.+)$/gm, (_m, name) => `console.log(${JSON.stringify(MARK)} + ${JSON.stringify(name)});`);
  fs.writeFileSync(path.join(cwd, "tutorial.mjs"), marked);
  const parts = run(cwd, process.execPath, "tutorial.mjs").split(MARK).slice(1);
  return Object.fromEntries(parts.map((p) => [p.slice(0, p.indexOf("\n")), p.slice(p.indexOf("\n") + 1).trimEnd()]).filter(([, text]) => text));
}

const python = [path.join(root, ".venv/bin/python3"), "python3", "python"].find((p) => {
  try {
    execFileSync(p, ["-c", "import sklearn, pandas"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
});

const all = fs.readdirSync(dir, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name);
const names = args.length ? args : all;
for (const n of names) if (!all.includes(n)) throw new Error(`no tutorial "${n}" (${all.join(", ")})`);

const work = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-tutorials-"));
fs.writeFileSync(path.join(work, "package.json"), JSON.stringify({ name: "tutorials", private: true }));
if (linked) {
  fs.mkdirSync(path.join(work, "node_modules"));
  fs.symlinkSync(pkgDir, path.join(work, "node_modules/spinoml"), "junction");
} else {
  if (!tarballArg) npm(root, "run", "package:build");
  console.log("Installing the package");
  npm(work, "install", "--no-audit", "--no-fund", tarballArg ?? path.join(work, npm(pkgDir, "pack", "--ignore-scripts", "--pack-destination", work).trim().split("\n").pop()));
}

const packages = [...new Set(names.flatMap((id) => setupOf(id).packages ?? []))];
if (packages.length) npm(work, "install", "--no-audit", "--no-fund", ...packages);

/** Files of a ZIP: `tar` reads ZIP files on macOS and Windows, not on Linux. */
function extract(cwd, zip, files) {
  if (process.platform === "linux") run(cwd, "unzip", "-oq", zip, ...files);
  else run(cwd, "tar", "-xf", zip, ...files);
}

/** The folder of a tutorial, with its dataset and the files it needs from another (which is then run). */
async function folderOf(id) {
  const cwd = path.join(work, id);
  if (fs.existsSync(cwd)) return cwd;
  fs.mkdirSync(cwd);
  const setup = setupOf(id);
  if (setup.dataset) {
    const data = await dataset(setup.dataset);
    fs.copyFileSync(data.file, path.join(cwd, data.name));
    if (setup.dataset.unzip) extract(cwd, data.name, setup.dataset.unzip);
  }
  for (const f of setup.files ?? []) fs.copyFileSync(path.join(dir, id, f), path.join(cwd, f));
  for (const [other, files] of Object.entries(setup.needs ?? {})) {
    const from = await folderOf(other);
    if (!files.every((f) => fs.existsSync(path.join(from, f)))) printed(from, fs.readFileSync(path.join(dir, other, "tutorial.mjs"), "utf8"));
    for (const f of files) fs.copyFileSync(path.join(from, f), path.join(cwd, f));
  }
  return cwd;
}

let failed = 0;
for (const id of names) {
  const source = path.join(dir, id);
  const started = Date.now();
  try {
    const cwd = await folderOf(id);
    const special = path.join(source, "run.mjs");
    const output = fs.existsSync(special) ? await (await import(pathToFileURL(special).href)).run({ source, cwd, work, record }) : printed(cwd, fs.readFileSync(path.join(source, "tutorial.mjs"), "utf8"));
    const drawings = fs.readdirSync(cwd).filter((f) => f.endsWith(".svg"));
    if (record) {
      fs.writeFileSync(path.join(source, "output.json"), `${JSON.stringify(output, null, 2)}\n`);
      // Without the chart document, which the page does not need.
      for (const f of drawings) fs.writeFileSync(path.join(source, f), fs.readFileSync(path.join(cwd, f), "utf8").replace(/<metadata[\s\S]*?<\/metadata>\s*/, ""));
    } else {
      const expected = JSON.parse(fs.readFileSync(path.join(source, "output.json"), "utf8"));
      for (const part of new Set([...Object.keys(expected), ...Object.keys(output)])) if (output[part] !== expected[part]) throw new Error(`"${part}" printed\n${output[part]}\ninstead of\n${expected[part]}`);
      for (const f of fs.readdirSync(source).filter((x) => x.endsWith(".svg"))) if (!drawings.includes(f)) throw new Error(`${f} was not drawn`);
    }
    let compared = "";
    if (fs.existsSync(path.join(source, "compare.py"))) {
      if (python) {
        for (const f of ["compare.mjs", "compare.py"]) fs.copyFileSync(path.join(source, f), path.join(cwd, f));
        run(cwd, process.execPath, "compare.mjs");
        compared = `; ${run(cwd, python, "compare.py").trim()}`;
      } else compared = "; not compared with scikit-learn (Python has no scikit-learn here)";
    }
    console.log(`OK   ${id} (${Math.round((Date.now() - started) / 1000)} s)${record ? ": recorded" : ""}${compared}`);
  } catch (error) {
    failed++;
    console.error(`FAIL ${id}: ${error.message}`);
  }
}
fs.rmSync(work, { recursive: true, force: true });
if (failed) process.exitCode = 1;
