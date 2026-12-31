#!/usr/bin/env node
/**
 * Draws the pictures of the chart pages of the Documentation (`website/docs/charts/<chart>.svg`): it
 * runs the example of each page, on the fictional files of `website/docs/example-files.ts`, with the
 * package as it was last built (`npm run package:build`). A picture is therefore always what its example draws.
 *
 *   npm run docs:charts [-- <chart>… ]
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const out = path.join(root, "website/docs/charts");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-docs-charts-"));

// ── The examples, run by the package.
const entry = { contents: `export { chartExamples } from "./website/docs/reference/pages-charts"; export { exampleFiles } from "./website/docs/example-files";`, resolveDir: root, loader: "ts" };
const bundled = await build({ stdin: entry, bundle: true, write: false, platform: "node", format: "esm", logLevel: "error", loader: { ".md": "text" } });
const { chartExamples, exampleFiles } = await import(`data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].contents).toString("base64")}`);
const examples = chartExamples();
for (const [name, text] of Object.entries(exampleFiles())) fs.writeFileSync(path.join(tmp, name), text);
fs.mkdirSync(path.join(tmp, "node_modules"));
fs.symlinkSync(path.join(root, "package"), path.join(tmp, "node_modules/spinoml"), "junction");
fs.writeFileSync(path.join(tmp, "package.json"), '{ "type": "module" }');
fs.mkdirSync(out, { recursive: true });
const only = process.argv.slice(2);
try {
  for (const [kind, code] of Object.entries(examples)) {
    if (only.length && !only.includes(kind)) continue;
    fs.writeFileSync(path.join(tmp, `${kind}.mjs`), code);
    execFileSync(process.execPath, [`${kind}.mjs`], { cwd: tmp, encoding: "utf8", timeout: 300_000 });
    // The description of the chart, held in the file for `Chart.load`, is of no use to the page.
    const svg = fs.readFileSync(path.join(tmp, `${kind}.svg`), "utf8").replace(/<metadata[\s\S]*?<\/metadata>/, "");
    fs.writeFileSync(path.join(out, `${kind}.svg`), svg);
    console.log(`${kind}.svg (${Math.round(svg.length / 1024)} KB)`);
  }
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
