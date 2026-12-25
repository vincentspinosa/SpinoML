/**
 * The shipped file is the tested code (Proving scientific accuracy §3.8.3): the engine embedded in the built
 * dist/index.html runs a fixed workload inside the browser and in Node; every result must be identical bit for
 * bit. Run with each Playwright project (Chromium, Firefox, WebKit) and on each CI platform (Linux, macOS,
 * Windows; x86 and ARM): WebAssembly arithmetic is deterministic apart from NaN payloads.
 */
import { test, expect } from "playwright/test";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { engineProbe } from "./engine-probe";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = path.join(repoRoot, "dist/index.html");

/** The engine bytes embedded in the shipped page (base64 of a module starting with "\0asm"). */
function shippedEngine(): string {
  const html = fs.readFileSync(indexHtml, "utf8");
  const m = html.match(/"(AGFzbQ[A-Za-z0-9+/=]+)"/);
  if (!m) throw new Error("No embedded Wasm engine found in dist/index.html — run npm run build first");
  return m[1]!;
}

test("the shipped engine gives bit-identical results in the browser and in Node", async ({ page, browserName }) => {
  const wasm = shippedEngine();
  // The embedded engine is the one the accuracy suites ran on.
  expect(Buffer.from(wasm, "base64").equals(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm"))), "dist/index.html embeds build/spinoml-engine.wasm").toBe(true);
  const node = await engineProbe(wasm);
  await page.goto(`file://${indexHtml}`);
  const browser = await page.evaluate(engineProbe, wasm);
  expect(browser.length).toBe(node.length);
  const diff = node.map((v, i) => (v === browser[i] ? null : `${i}: node ${v} vs ${browserName} ${browser[i]}`)).filter(Boolean);
  expect(diff, diff.slice(0, 5).join("; ")).toEqual([]);
  fs.mkdirSync(path.join(repoRoot, "validation/platform"), { recursive: true });
  fs.writeFileSync(path.join(repoRoot, `validation/platform/${process.platform}-${process.arch}-${browserName}.json`), `${JSON.stringify({ platform: process.platform, arch: process.arch, node: process.version, browser: browserName, results: node.length, identical: true, sha256: crypto.createHash("sha256").update(node.join(",")).digest("hex") }, null, 1)}\n`);
});
