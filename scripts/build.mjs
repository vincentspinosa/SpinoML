import * as esbuild from "esbuild";
import { execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function run(cmd) {
  console.log(`$ ${cmd}`);
  execSync(cmd, { cwd: repoRoot, stdio: "inherit" });
}

run("npm run asbuild");

const wasmPath = path.join(repoRoot, "build/spinoml-engine.wasm");
const wasmBase64 = fs.readFileSync(wasmPath).toString("base64");

// Classic (non-module) Blob workers are more reliable under file:// than
 // `new Worker(blob, { type: "module" })` in Chromium.
const workerBundled = await esbuild.build({
  entryPoints: [path.join(repoRoot, "src/workers/engine-worker.ts")],
  bundle: true,
  write: false,
  format: "iife",
  platform: "browser",
  target: "es2022",
  minify: false,
  legalComments: "none",
});

const workerSource = workerBundled.outputFiles[0].text;

/** The validation summary without the per-suite lists (only what the Documentation shows). */
function slimValidation(s) {
  const row = (r) => ({ id: r.id, label: r.label, reference: r.reference, status: r.status, tests: r.tests, parity: { cases: r.parity?.cases ?? 0, worst: r.parity?.worst ? { maxError: r.parity.worst.maxError, tolerance: r.parity.worst.tolerance } : null }, divergences: (r.divergences ?? []).length });
  // The proof of the proof (Proving scientific accuracy §5, §6.3): mutation score, engine hash, reference versions.
  const mutantsFile = path.join(repoRoot, "validation/mutants.json");
  const m = fs.existsSync(mutantsFile) ? JSON.parse(fs.readFileSync(mutantsFile, "utf8")) : null;
  const env = s.environment ?? {};
  const proof = {
    mutation: m ? { killed: m.killed, total: m.killed + m.survived.length, equivalent: m.equivalent.length, date: String(m.generatedAt).slice(0, 10) } : null,
    engineSha256: env.engineSha256 ?? null,
    python: env.reference?.python ?? null,
    libraries: env.reference?.libraries ?? null,
  };
  return { generatedAt: s.generatedAt, appVersion: s.appVersion, totals: s.totals, algorithms: s.algorithms.map(row), operations: s.operations.map(row), metrics: s.metrics.map(row), charts: (s.charts ?? []).map(row), annex: (s.annex ?? []).map(row), proof };
}

const appBundled = await esbuild.build({
  entryPoints: [path.join(repoRoot, "src/main.tsx")],
  bundle: true,
  write: false,
  format: "iife",
  platform: "browser",
  target: "es2022",
  // Preact JSX (UI plan U0): automatic runtime, bundled into the single file.
  jsx: "automatic",
  jsxImportSource: "preact",
  // Documentation [D21]: Markdown as text, screenshots as data URLs (no request after load).
  loader: { ".json": "json", ".md": "text", ".webp": "dataurl" },
  define: {
    // Accuracy against reference libraries [D18], trimmed for the Documentation.
    __SPINOM_VALIDATION__: JSON.stringify(slimValidation(JSON.parse(fs.readFileSync(path.join(repoRoot, "validation/summary.json"), "utf8")))),
    __SPINOM_WASM_BASE64__: JSON.stringify(wasmBase64),
    __SPINOM_WORKER_SOURCE__: JSON.stringify(workerSource),
    // Tutorial dataset [D20], embedded once as text (Preprocessing empty state, Get Started).
    __SPINOM_TUTORIAL_CSV__: JSON.stringify(fs.readFileSync(path.join(repoRoot, "src/assets/breast-cancer-dataset.csv"), "utf8")),
  },
  minify: false,
  legalComments: "none",
});

const js = appBundled.outputFiles[0].text;
const css =
  fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8") +
  "\n" +
  fs.readFileSync(path.join(repoRoot, "src/styles/app.css"), "utf8");

// Favicon: a white "S" on the header's dark-theme background. The colours come from the palette
// (the dark theme's --color-white for the background, the light one for the letter), so the gate
// "no colour literal outside palette.css" holds. PNG copies for browsers without SVG favicons.
const paletteCss = fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8");
const paletteVar = (block, name) => {
  const m = new RegExp(`${block.replace(/[[\]"]/g, "\\$&")}\\s*\\{([^}]*)\\}`).exec(paletteCss);
  const v = m && new RegExp(`${name}\\s*:\\s*([^;]+);`).exec(m[1]);
  if (!v) throw new Error(`Favicon: ${name} not found in ${block} (src/styles/palette.css)`);
  return v[1].trim();
};
const faviconSvg = fs
  .readFileSync(path.join(repoRoot, "src/assets/favicon.svg"), "utf8")
  .trim()
  .replace("{{bg}}", paletteVar('body[data-theme="dark"]', "--color-white"))
  .replace("{{fg}}", paletteVar(":root", "--color-white"));
const faviconPng = (size) => fs.readFileSync(path.join(repoRoot, `src/assets/favicon-${size}.png.b64`), "utf8").trim();
const faviconLinks = [
  `<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,${encodeURIComponent(faviconSvg)}">`,
  `<link rel="icon" type="image/png" sizes="32x32" href="data:image/png;base64,${faviconPng(32)}">`,
  `<link rel="apple-touch-icon" href="data:image/png;base64,${faviconPng(180)}">`,
].join("\n");

// Meta description, keywords and author (SDK Implementation, Step 15): the description is the landing page's hero title.
const locale = JSON.parse(fs.readFileSync(path.join(repoRoot, "src/locales/en.json"), "utf8"));
const attr = (v) => String(v).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const metaTags = [
  `<meta name="description" content="${attr(locale["landing.hero.title"])}">`,
  `<meta name="keywords" content="${attr(["Machine Learning", "ML", "Deep Learning", "Data", "Free", "Private"].join(", "))}">`,
  `<meta name="author" content="Vincent Spinosa">`,
].join("\n");

const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
${metaTags}
<title>SpinoML</title>
${faviconLinks}
<style>
${css}
</style>
</head>
<body data-theme="dark">
<div id="app"></div>
<script>
${js}
</script>
</body>
</html>
`;

const dist = path.join(repoRoot, "dist");
fs.mkdirSync(dist, { recursive: true });
fs.writeFileSync(path.join(dist, "index.html"), html);
fs.copyFileSync(path.join(repoRoot, "LICENSE"), path.join(dist, "LICENSE"));
fs.writeFileSync(
  path.join(dist, "README.md"),
  `# SpinoML distribution

Open \`index.html\` directly (double-click / file://). No server, npm, or network is required after download.

Engine: spinoml-wasm-cpu 1.0.0 / AssemblyScript 0.28.21
`,
);

console.log(`Wrote ${path.join(dist, "index.html")} (${html.length} bytes)`);

// Bundle size budget (MVP plan 4.2: the embedded tutorial dataset is checked against it). The
// single file holds the app, the Wasm engine, the worker and the tutorial CSV.
const BUNDLE_BUDGET_BYTES = 12 * 1024 * 1024;
const bytes = Buffer.byteLength(html, "utf8");
if (bytes > BUNDLE_BUDGET_BYTES) {
  console.error(`dist/index.html is ${(bytes / 1048576).toFixed(2)} MiB, over the ${BUNDLE_BUDGET_BYTES / 1048576} MiB budget.`);
  process.exit(1);
}
console.log(`Bundle: ${(bytes / 1048576).toFixed(2)} MiB of the ${BUNDLE_BUDGET_BYTES / 1048576} MiB budget.`);
console.log(`Embedded Wasm: ${wasmBase64.length} base64 chars`);
