/** Builds the website: dist/index.html, one file with the texts, the styles and the code; and dist/tutorials, which leads to its tutorials. */
import * as esbuild from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

/** The validation summary without the per-suite lists (only what the Documentation shows). */
function slimValidation(s) {
  const row = (r) => ({ id: r.id, label: r.label, reference: r.reference, status: r.status, tests: r.tests, parity: { cases: r.parity?.cases ?? 0, worst: r.parity?.worst ? { maxError: r.parity.worst.maxError, tolerance: r.parity.worst.tolerance } : null }, divergences: (r.divergences ?? []).length });
  // The proof of the proof (Proving scientific accuracy): mutation score, engine hash, reference versions.
  const mutantsFile = path.join(repoRoot, "validation/mutants.json");
  const m = fs.existsSync(mutantsFile) ? JSON.parse(fs.readFileSync(mutantsFile, "utf8")) : null;
  const env = s.environment ?? {};
  const proof = {
    mutation: m ? { killed: m.killed, total: m.killed + m.survived.length, equivalent: m.equivalent.length, date: String(m.generatedAt).slice(0, 10) } : null,
    engineSha256: env.engineSha256 ?? null,
    python: env.reference?.python ?? null,
    libraries: env.reference?.libraries ?? null,
  };
  return { generatedAt: s.generatedAt, spinomlVersion: s.spinomlVersion, totals: s.totals, algorithms: s.algorithms.map(row), operations: s.operations.map(row), metrics: s.metrics.map(row), charts: (s.charts ?? []).map(row), annex: (s.annex ?? []).map(row), proof };
}

/** The files of the tutorials and of the landing page's example are shown by the page, not run by it. */
const tutorialScripts = {
  name: "tutorial-scripts",
  setup(build) {
    build.onLoad({ filter: /examples[\\/](landing\.mjs|tutorials[\\/].*(\.(mjs|js|jsx|svg)|Dockerfile))$/ }, (args) => ({ contents: fs.readFileSync(args.path, "utf8"), loader: "text" }));
  },
};
const appBundled = await esbuild.build({
  entryPoints: [path.join(repoRoot, "website/main.tsx")],
  bundle: true,
  write: false,
  format: "iife",
  platform: "browser",
  target: "es2022",
  // Preact JSX: automatic runtime, bundled into the single file.
  jsx: "automatic",
  jsxImportSource: "preact",
  // Documentation: Markdown as text.
  loader: { ".json": "json", ".md": "text", ".svg": "text", ".csv": "text", ".jpg": "dataurl" },
  plugins: [tutorialScripts],
  define: {
    // Accuracy against reference libraries, trimmed for the Documentation.
    __SPINOM_VALIDATION__: JSON.stringify(slimValidation(JSON.parse(fs.readFileSync(path.join(repoRoot, "validation/summary.json"), "utf8")))),
  },
  minify: false,
  legalComments: "none",
});

const js = appBundled.outputFiles[0].text;
const css =
  fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8") +
  "\n" +
  fs.readFileSync(path.join(repoRoot, "website/app.css"), "utf8");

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
  .readFileSync(path.join(repoRoot, "website/assets/favicon.svg"), "utf8")
  .trim()
  .replace("{{bg}}", paletteVar('body[data-theme="dark"]', "--color-white"))
  .replace("{{fg}}", paletteVar(":root", "--color-white"));
const faviconPng = (size) => fs.readFileSync(path.join(repoRoot, `website/assets/favicon-${size}.png.b64`), "utf8").trim();
const faviconLinks = [
  `<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,${encodeURIComponent(faviconSvg)}">`,
  `<link rel="icon" type="image/png" sizes="32x32" href="data:image/png;base64,${faviconPng(32)}">`,
  `<link rel="apple-touch-icon" href="data:image/png;base64,${faviconPng(180)}">`,
].join("\n");

// Meta description, keywords and author: the description is the landing page's hero title.
const locale = JSON.parse(fs.readFileSync(path.join(repoRoot, "website/en.json"), "utf8"));
const attr = (v) => String(v).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const PAGE_TITLE = "SpinoML: machine learning for Node.js";
const metaTags = [
  `<meta name="description" content="${attr(locale["landing.hero.title"])}">`,
  `<meta name="keywords" content="${attr(["Machine Learning", "ML", "Deep Learning", "Data", "npm", "Node.js", "TypeScript", "Free", "Private"].join(", "))}">`,
  `<meta name="author" content="Vincent Spinosa">`,
  // What a shared link shows.
  `<meta property="og:type" content="website">`,
  `<meta property="og:site_name" content="SpinoML">`,
  `<meta property="og:title" content="${attr(PAGE_TITLE)}">`,
  `<meta property="og:description" content="${attr(locale["landing.hero.title"])}">`,
  `<meta property="og:url" content="https://spinoml.com">`,
].join("\n");

const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
${metaTags}
<title>${PAGE_TITLE}</title>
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
// spinoml.com/tutorials, typed without the "#", opens the tutorials.
fs.mkdirSync(path.join(dist, "tutorials"), { recursive: true });
fs.writeFileSync(
  path.join(dist, "tutorials/index.html"),
  `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=/#/tutorials">
<title>SpinoML: tutorials</title>
</head>
<body><a href="/#/tutorials">Tutorials</a></body>
</html>
`,
);
// spinoml.com/llms.txt and spinoml.com/llms/…: the Documentation for AI tools, the same files as in the npm package.
fs.copyFileSync(path.join(repoRoot, "package/llms.txt"), path.join(dist, "llms.txt"));
fs.rmSync(path.join(dist, "llms"), { recursive: true, force: true });
fs.cpSync(path.join(repoRoot, "package/llms"), path.join(dist, "llms"), { recursive: true });
fs.copyFileSync(path.join(repoRoot, "LICENSE"), path.join(dist, "LICENSE"));
fs.writeFileSync(
  path.join(dist, "README.md"),
  `# The SpinoML website

Open \`index.html\` in a browser. It is one file, and needs no server.
`,
);

console.log(`Wrote ${path.join(dist, "index.html")} (${html.length} bytes)`);

// Size budget of the single file.
const BUNDLE_BUDGET_BYTES = 12 * 1024 * 1024;
const bytes = Buffer.byteLength(html, "utf8");
if (bytes > BUNDLE_BUDGET_BYTES) {
  console.error(`dist/index.html is ${(bytes / 1048576).toFixed(2)} MiB, over the ${BUNDLE_BUDGET_BYTES / 1048576} MiB budget.`);
  process.exit(1);
}
console.log(`Bundle: ${(bytes / 1048576).toFixed(2)} MiB of the ${BUNDLE_BUDGET_BYTES / 1048576} MiB budget.`);
