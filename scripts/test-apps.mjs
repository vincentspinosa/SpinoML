#!/usr/bin/env node
/**
 * Runs the applications of examples/apps with the package as npm would install it: `npm pack`, then
 * in a new folder `npm install`, start, one prediction (compared with the value the package gives
 * outside any application), stop.
 *
 *   npm run test:apps [-- <app>… ] [--package <file.tgz>]
 *
 * On Linux without a display, the electron application needs xvfb-run.
 */
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkgDir = path.join(root, "package");
const appsDir = path.join(root, "examples/apps");
const args = process.argv.slice(2);
const given = args.indexOf("--package");
const tarballArg = given >= 0 ? path.resolve(args.splice(given, 2)[1]) : null;
const windows = process.platform === "win32";
const npm = (cwd, ...a) => execFileSync(windows ? "npm.cmd" : "npm", a, { cwd, encoding: "utf8", shell: windows, stdio: ["ignore", "pipe", "inherit"] });
/** Run a command with a deadline that also stops the programs it started. */
function runTimed(cwd, command, a, env, seconds) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, a, { cwd, env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"], detached: !windows });
    let output = "";
    for (const s of [child.stdout, child.stderr]) s.on("data", (x) => (output += x));
    const stop = () => {
      if (windows) execFileSync("taskkill", ["/pid", String(child.pid), "/T", "/F"], { stdio: "ignore" });
      else process.kill(-child.pid, "SIGKILL");
    };
    const timer = setTimeout(() => {
      stop();
      reject(new Error(`it did not end within ${seconds} s. It printed:\n${output || "(nothing)"}`));
    }, seconds * 1000);
    child.once("error", reject);
    child.once("close", (code) => {
      clearTimeout(timer);
      if (code === 0) resolve(output);
      else reject(new Error(`it ended with code ${code}. It printed:\n${output}`));
    });
  });
}
const run = (cwd, command, a, env = {}) => execFileSync(command, a, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 300_000, env: { ...process.env, ...env } });
const check = (ok, message) => {
  if (!ok) throw new Error(message);
};
const close = (a, b) => Math.abs(a - b) < 1e-9;

const work = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-apps-"));
if (!tarballArg) npm(root, "run", "package:build");
const tarball = tarballArg ?? path.join(work, npm(pkgDir, "pack", "--ignore-scripts", "--pack-destination", work).trim().split("\n").pop());

/** Start a server, wait until it answers, use it, stop it. */
async function withServer(cwd, a, port, use) {
  const server = spawn(process.execPath, a, { cwd, env: { ...process.env, PORT: String(port) }, stdio: ["ignore", "pipe", "pipe"] });
  let output = "";
  for (const s of [server.stdout, server.stderr]) s.on("data", (x) => (output += x));
  const ended = new Promise((resolve) => server.once("exit", resolve));
  const url = `http://localhost:${port}`;
  try {
    for (let i = 0; ; i++) {
      if (server.exitCode !== null || i > 200) throw new Error(`the server did not start:\n${output}`);
      if (await fetch(url).then(() => true, () => false)) break;
      await new Promise((r) => setTimeout(r, 150));
    }
    return await use(url);
  } catch (error) {
    throw new Error(`${error.message}\n${output}`);
  } finally {
    server.kill();
    await ended;
  }
}
const post = async (url, body) => {
  const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: typeof body === "string" ? body : JSON.stringify(body) });
  return { status: r.status, body: await r.json() };
};
/** The package as installed in the application's folder. */
const installed = (dir) => import(pathToFileURL(path.join(dir, "node_modules/spinoml/dist/index.js")).href);

const row = { radius_mean: 17.99, texture_mean: 10.38, smoothness_mean: 0.1184, concavity_mean: 0.3001 };
const tests = {
  commonjs(dir) {
    const out = run(dir, process.execPath, ["index.js"]).trim();
    check(out === "passed", `it printed ${out}`);
    return "predicts passed";
  },

  "background-job"(dir) {
    const out = JSON.parse(run(dir, process.execPath, ["job.mjs"]).trim());
    check(out.accuracy > 0.9, `accuracy ${out.accuracy}`);
    for (const f of out.files) check(fs.statSync(path.join(dir, f)).size > 1000, `${f} is missing or empty`);
    return `accuracy ${out.accuracy.toFixed(3)}, model and report written, and it ended by itself`;
  },

  async "http-server"(dir) {
    run(dir, process.execPath, ["train.mjs"]);
    const { Model, SpinoML } = await installed(dir);
    const want = await (await Model.load(path.join(dir, "model.json"))).predict(row);
    await SpinoML.close();
    return withServer(dir, ["server.mjs"], 34571, async (url) => {
      const schema = await (await fetch(`${url}/schema`)).json();
      check(schema.required.length === 4, "the schema");
      const one = await post(`${url}/predict`, row);
      check(one.status === 200 && one.body.predictions[0] === want.predictions[0] && close(one.body.probabilities[0][1], want.proba[0][1]), `one row: ${JSON.stringify(one)}`);
      const two = await post(`${url}/predict`, [row, row]);
      check(two.body.predictions.length === 2, `two rows: ${JSON.stringify(two)}`);
      for (const bad of [{ ...row, radius_mean: "big" }, { radius_mean: 1 }, [], "{"]) check((await post(`${url}/predict`, bad)).status === 400, `${JSON.stringify(bad)} was accepted`);
      return `predicts ${one.body.predictions[0]} (${one.body.probabilities[0][1].toFixed(3)}), refuses invalid rows`;
    });
  },

  async nextjs(dir) {
    const next = path.join(dir, "node_modules/next/dist/bin/next");
    run(dir, process.execPath, [next, "build"], { NEXT_TELEMETRY_DISABLED: "1" });
    const { Dataset, LogisticRegression, SpinoML } = await installed(dir);
    const want = await (await new LogisticRegression().train("diagnosis", await Dataset.tutorial(), { features: { include: ["radius_mean", "texture_mean"] } })).model.predict(row);
    await SpinoML.close();
    return withServer(dir, [next, "start", "-p", "34572"], 34572, async (url) => {
      const got = await post(`${url}/api/predict`, row);
      check(got.status === 200 && got.body.predictions[0] === want.predictions[0] && close(got.body.probabilities[0][1], want.proba[0][1]), JSON.stringify(got));
      const bad = await post(`${url}/api/predict`, { radius_mean: "big", texture_mean: 1 });
      check(bad.status === 400 && /must be a number/.test(bad.body.error), JSON.stringify(bad));
      const page = await (await fetch(url)).text();
      check(/Accuracy on the test rows/.test(page) && page.includes("ROC"), "the page");
      return `predicts ${got.body.predictions[0]} (${got.body.probabilities[0][1].toFixed(3)}), the page holds the chart`;
    });
  },

  async electron(dir) {
    const cli = path.join(dir, "node_modules/electron/cli.js");
    const headless = process.platform === "linux" && !process.env.DISPLAY;
    const flags = process.platform === "linux" ? ["--no-sandbox"] : [];
    const out = await runTimed(dir, headless ? "xvfb-run" : process.execPath, [...(headless ? ["-a", process.execPath] : []), cli, ".", ...flags], { SPINOML_TEST: "1", ELECTRON_ENABLE_LOGGING: "1" }, 90);
    const line = out.split("\n").find((l) => l.startsWith("{"));
    check(line, `it printed ${out}`);
    const shown = JSON.parse(line);
    check(/^Done: accuracy 9\d/.test(shown.last) && shown.updates > 2, line);
    return `the window shows the progress (${shown.updates} updates), then “${shown.last}”`;
  },
};

const wanted = args.length ? args : Object.keys(tests);
let failed = 0;
for (const name of wanted) {
  const test = tests[name];
  if (!test) throw new Error(`no application "${name}" (${Object.keys(tests).join(", ")})`);
  const dir = path.join(work, name);
  try {
    fs.cpSync(path.join(appsDir, name), dir, { recursive: true, filter: (f) => !/node_modules|\.next/.test(path.relative(appsDir, f)) });
    const file = path.join(dir, "package.json");
    const pkg = JSON.parse(fs.readFileSync(file, "utf8"));
    pkg.dependencies.spinoml = `file:${tarball}`;
    fs.writeFileSync(file, JSON.stringify(pkg, null, 2));
    console.log(`…       ${name}: installing its packages${name === "electron" ? " (the first time, Electron downloads a large file: this can take several minutes)" : ""}`);
    npm(dir, "install", "--no-audit", "--no-fund", "--loglevel=error");
    console.log(`…       ${name}: running`);
    console.log(`OK      ${name}: ${await test(dir)}`);
  } catch (error) {
    failed++;
    console.log(`FAILED  ${name}: ${error.message}\n${error.stdout ?? ""}${error.stderr ?? ""}`);
  }
}
fs.rmSync(work, { recursive: true, force: true });
process.exit(failed ? 1 : 0);
