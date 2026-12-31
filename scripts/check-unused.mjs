#!/usr/bin/env node
/**
 * Finds what nothing uses: the files of src/ and website/, the texts and the styles.
 *   node scripts/check-unused.mjs          fails when something is unused
 *   node scripts/check-unused.mjs --list   also prints, for each file, who uses it
 * A file is in use when the package, the site or a script reaches it by its imports (types included).
 * A file that only tests reach is not in use, except those of KEPT.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const list = process.argv.includes("--list");

/** Files that only tests use, kept on purpose: the reason. */
const KEPT = {
  "src/validation/annex.ts": "the list of the items that the accuracy tests must cover",
  "src/models/register-implemented.ts": "imported by the accuracy tests of the models",
  "src/pipeline/index.ts": "imported by the accuracy tests of the preprocessing",
  "src/profiling/index.ts": "imported by an accuracy test of the profile",
  "src/report/index.ts": "imported by an accuracy test of the reports",
};

const walk = (dir) => {
  const abs = path.join(root, dir);
  if (!fs.existsSync(abs)) return [];
  return fs.readdirSync(abs, { withFileTypes: true }).flatMap((e) => {
    if (e.name === "node_modules" || e.name === "dist") return [];
    const rel = `${dir}/${e.name}`;
    return e.isDirectory() ? walk(rel) : [rel];
  });
};
const isCode = (f) => /\.(ts|tsx|mts|mjs|js)$/.test(f);
const isFile = (f) => fs.existsSync(path.join(root, f)) && fs.statSync(path.join(root, f)).isFile();

function resolveImport(from, spec) {
  if (!spec.startsWith(".")) return null;
  const base = path.posix.join(path.posix.dirname(from), spec);
  for (const f of [base, `${base}.ts`, `${base}.tsx`, `${base}.mjs`, base.replace(/\.js$/, ".ts"), `${base}/index.ts`, `${base}/index.tsx`]) if (isFile(f)) return f;
  return null;
}
const cache = new Map();
/** Files that a file imports, and files of src/ and website/ that it names as a text (build scripts read some that way). */
function importsOf(file) {
  if (!cache.has(file)) {
    const text = fs.readFileSync(path.join(root, file), "utf8");
    const out = isCode(file) ? ts.preProcessFile(text, true, true).importedFiles.map((i) => resolveImport(file, i.fileName)).filter(Boolean) : [];
    if (isCode(file) && !file.startsWith("src/")) for (const m of text.matchAll(/["'`/]((?:src|website)\/[\w./-]+\.\w+)["'`]/g)) if (isFile(m[1])) out.push(m[1]);
    cache.set(file, out);
  }
  return cache.get(file);
}
function reach(entries) {
  const seen = new Set();
  const queue = [...entries];
  while (queue.length) {
    const f = queue.pop();
    if (seen.has(f)) continue;
    seen.add(f);
    queue.push(...importsOf(f));
  }
  return seen;
}

const scripts = walk("scripts").filter(isCode);
const groups = {
  package: reach([...walk("package/src").filter(isCode), "package/build.mjs"]),
  site: reach(["website/main.tsx", "scripts/build.mjs"]),
  scripts: reach(scripts.filter((f) => f !== "scripts/build.mjs" && f !== "scripts/check-unused.mjs")),
  accuracy: reach([...walk("tests/accuracy"), ...walk("tests/validation")].filter(isCode)),
  "other tests": reach([...walk("tests/unit"), ...walk("tests/site"), ...walk("tests/helpers"), ...walk("package/tests")].filter(isCode)),
};
const problems = [];
for (const f of [...walk("src"), ...walk("website")]) {
  if (f.endsWith(".d.ts") || f.endsWith(".png.b64")) continue; // the icons are read by name (scripts/build.mjs)
  const users = Object.entries(groups).filter(([, g]) => g.has(f)).map(([n]) => n);
  if (list) console.log(`${f}\t${users.join(", ") || "nothing"}`);
  if (!users.some((u) => ["package", "site", "scripts"].includes(u))) {
    if (!KEPT[f]) problems.push(`${f}: used by ${users.join(" and ") || "nothing"} only`);
  } else if (KEPT[f]) problems.push(`${f} is in KEPT but is used by ${users.join(", ")}: remove it from KEPT`);
}
for (const f of Object.keys(KEPT)) if (!isFile(f)) problems.push(`${f} is in KEPT but does not exist`);

// The texts: each one is used, and each one that is used exists.
const read = (f) => fs.readFileSync(path.join(root, f), "utf8");
for (const [file, folder] of [["src/i18n/en.json", /^(src|package)\//], ["website/en.json", /^website\//]]) {
  const texts = JSON.parse(read(file));
  const code = [...new Set([...groups.site, ...groups.package])].filter((f) => isCode(f) && folder.test(f)).map(read).join("\n");
  const strings = new Set([...code.matchAll(/["'`]([a-zA-Z][\w]*(?:\.[\w-]+)+)["'`]/g)].map((m) => m[1]));
  // `landing.engine.${key}.title`
  const patterns = [...code.matchAll(/`([a-zA-Z][\w]*\.(?:[\w.-]|\$\{[^}`]*\})*)`/g)].filter((m) => m[1].includes("${")).map((m) => new RegExp(`^${m[1].replace(/\$\{[^}]*\}/g, "\0").replace(/[.\-]/g, "\\$&").replace(/\0/g, "[\\w-]+")}$`));
  for (const k of Object.keys(texts)) if (!strings.has(k) && !patterns.some((p) => p.test(k))) problems.push(`${file}: "${k}" is not used`);
  for (const m of code.matchAll(/\bt\(\s*"([a-z]\w*(?:\.[\w-]+)+)"/g)) if (!(m[1] in texts)) problems.push(`${file}: "${m[1]}" is missing`);
}

// The site's styles: every class of the style sheet is given to an element of the site.
const css = fs.readFileSync(path.join(root, "website/app.css"), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
const given = [...groups.site].filter((f) => f.startsWith("website/") && isCode(f)).flatMap((f) => [...read(f).matchAll(/\b(?:class|extra)=(?:"([^"]*)"|\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\})|classList\.\w+\("([^"]*)"/g)].map((m) => m[1] ?? m[2] ?? m[3])).join("\n");
const prefixes = [...given.matchAll(/([a-z][\w-]*-)\$\{/g)].map((m) => m[1]); // docs-callout-${kind}
for (const c of new Set([...css.matchAll(/\.(-?[a-zA-Z_][\w-]*)(?=[^{}]*\{)/g)].map((m) => m[1]))) if (!prefixes.some((x) => c.startsWith(x)) && !new RegExp(`(?<![\\w-])${c}(?![\\w-])`).test(given)) problems.push(`website/app.css: ".${c}" is not used`);

for (const p of problems) console.log(p);
console.log(problems.length ? `${problems.length} problem(s).` : "Nothing unused.");
process.exitCode = problems.length ? 1 : 0;
