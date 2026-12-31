#!/usr/bin/env node
/**
 * Same results on every platform (`npm run accuracy:platforms`): the engine inside the built npm package
 * runs a fixed workload under Node.js, and the digest of its results must be the committed one
 * (validation/platform.json). WebAssembly arithmetic is deterministic, apart from the payload of NaN.
 * Each run writes validation/platform/<system>-<processor>-node<version>.json, which the accuracy report shows.
 *
 *   npm run package:build && npm run accuracy:platforms
 *   npm run accuracy:platforms -- --record     writes the expected digest (only when the engine changes on purpose)
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sha256 = (data) => crypto.createHash("sha256").update(data).digest("hex");
const fail = (message) => {
  console.error(`accuracy:platforms: ${message}`);
  process.exit(1);
};

/** The engine held by the package's code (base64 of a module that starts with "\\0asm"). */
function packagedEngine() {
  const dist = path.join(root, "package/dist");
  if (!fs.existsSync(dist)) fail("the package is not built: run `npm run asbuild && npm run package:build`.");
  for (const f of fs.readdirSync(dist, { recursive: true })) {
    if (!/\.js$/.test(f)) continue;
    const m = /"(AGFzbQ[A-Za-z0-9+/=]+)"/.exec(fs.readFileSync(path.join(dist, f), "utf8"));
    if (m) return Buffer.from(m[1], "base64");
  }
  return fail("no engine in the package's code.");
}

/**
 * The workload: special functions, distributions, activations, the generator, correlation, sorting and a
 * k-means fit. Every result as the hexadecimal of its 64 bits.
 */
async function engineProbe(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, { env: { abort: () => { throw new Error("abort"); } } });
  const ex = instance.exports;
  const dv = new DataView(new ArrayBuffer(8));
  const out = [];
  const hex = (v) => { if (Number.isNaN(v)) return "NaN"; dv.setFloat64(0, v); return dv.getBigUint64(0).toString(16).padStart(16, "0"); };
  const put = (v) => { const p = ex.allocBytes(Math.max(1, v.length) * 8) >>> 0; new Float64Array(ex.memory.buffer, p, v.length).set(v); return p; };
  const read = (p, n) => Array.from(new Float64Array(ex.memory.buffer, p, n));
  const readI = (p, n) => Array.from(new Int32Array(ex.memory.buffer, p, n));
  let s = 12345;
  const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  // Inputs from +, −, × only: JavaScript's Math.log / Math.cos may differ by an ulp between JS engines.
  const gauss = () => r() + r() + r() + r() - 2;

  for (const x of [-30, -5.5, -1e-8, 0, 0.3, 1, 2.5, 7, 40, 1e-300]) out.push(hex(ex.specialErf(x)), hex(ex.statNormCdf(x)));
  for (const x of [0.001, 0.5, 1, 1.5, 7.25, 30, 171.5, 1e5]) out.push(hex(ex.specialLogGamma(x)), hex(ex.statGammaP(2.5, x)));
  for (const p of [1e-300, 1e-10, 0.025, 0.3, 0.5, 0.975, 1 - 1e-12]) out.push(hex(ex.specialInvNorm(p)));
  for (const [t, df] of [[0.5, 1], [2.1, 3], [-4, 10], [1.96, 1e6], [30, 2.5]]) out.push(hex(ex.statTCdf(t, df)), hex(ex.statTSf(t, df)));
  for (const [a, b, x] of [[0.5, 0.5, 0.3], [20, 0.5, 0.99], [2, 3, 0.4], [100, 200, 0.33]]) out.push(hex(ex.statBetaInc(a, b, x)));
  for (const [x, k] of [[0.1, 1], [3.84, 1], [20, 7], [250, 200]]) out.push(hex(ex.statChi2Cdf(x, k)));
  const act = ex.allocBytes(16) >>> 0;
  for (let kind = 0; kind <= 13; kind++) for (const x of [-3, -0.2, 0, 0.7, 5]) { ex.mlpActivation(kind, x, 0.01, 1, act, act + 8); out.push(...read(act, 2).map(hex)); }
  ex.prngSeed(BigInt("0x9e3779b97f4a7c15"));
  ex.prngSelectStream(0);
  for (let i = 0; i < 50; i++) out.push(hex(ex.prngNextF64()));

  const n = 300;
  const xs = Array.from({ length: n }, () => gauss() * 3 + 1);
  const ys = xs.map((x) => 0.7 * x + gauss());
  const px = put(xs);
  const py = put(ys);
  const o = ex.allocBytes(64) >>> 0;
  ex.statPearsonTest(px, py, n, o);
  out.push(...read(o, 2).map(hex));
  const scratch = ex.allocBytes(1 << 20) >>> 0;
  const idx = ex.allocBytes(n * 4) >>> 0;
  ex.argsort(px, n, idx);
  out.push(...readI(idx, n).map((v) => v.toString(16)));
  const X = xs.flatMap((x, i) => [x, ys[i]]);
  const pX = put(X);
  ex.prngSeed(BigInt(7));
  const k = 4;
  const centers = ex.allocBytes(k * 2 * 8) >>> 0, labels = ex.allocBytes(n * 4) >>> 0, inertia = ex.allocBytes(8) >>> 0, iters = ex.allocBytes(8) >>> 0;
  const rc = ex.kmeansFit(pX, n, 2, k, 0, 3, 300, 1e-6, scratch, centers, labels, inertia, iters);
  out.push(String(rc), ...read(centers, k * 2).map(hex), ...readI(labels, n).map(String), hex(read(inertia, 1)[0]));
  return out;
}

const engine = packagedEngine();
if (!engine.equals(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")))) fail("the package's engine is not build/spinoml-engine.wasm: run `npm run package:build`.");
const results = await engineProbe(engine);
const found = { engineSha256: sha256(engine), results: results.length, sha256: sha256(results.join(",")) };
const file = path.join(root, "validation/platform.json");
if (process.argv.includes("--record")) fs.writeFileSync(file, `${JSON.stringify(found, null, 1)}\n`);
const expected = JSON.parse(fs.readFileSync(file, "utf8"));
const identical = Object.keys(expected).every((k) => expected[k] === found[k]);

fs.mkdirSync(path.join(root, "validation/platform"), { recursive: true });
const name = `${process.platform}-${process.arch}-node${process.versions.node.split(".")[0]}`;
fs.writeFileSync(path.join(root, `validation/platform/${name}.json`), `${JSON.stringify({ platform: process.platform, arch: process.arch, node: process.version, ...found, identical }, null, 1)}\n`);
if (found.engineSha256 !== expected.engineSha256) fail(`the engine compiled here is ${found.engineSha256}, not the published ${expected.engineSha256}.`);
if (!identical) fail(`on ${name}, the digest of the ${found.results} results is ${found.sha256}, not ${expected.sha256}.`);
console.log(`accuracy:platforms: ${name}, Node ${process.version}: the ${found.results} results of the published engine are the expected ones, bit for bit (${found.sha256.slice(0, 16)}…).`);
