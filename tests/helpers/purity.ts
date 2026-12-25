/**
 * Shared by the two guardrail tests (SDK Implementation, Step 1 B): which source files exist under a
 * folder, and what in one of them ties it to the website's UI or to browser-only APIs.
 */
import fs from "node:fs";
import path from "node:path";

/** Every .ts / .tsx / .js / .mjs file under `dir` (none when the folder does not exist yet). */
export function sourceFiles(dir: string): string[] {
  if (!fs.existsSync(dir)) return [];
  const out: string[] = [];
  const walk = (d: string) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) {
        if (e.name !== "node_modules" && e.name !== "dist") walk(p);
      } else if (/\.(ts|tsx|js|mjs)$/.test(e.name) && !e.name.endsWith(".d.ts")) out.push(p);
    }
  };
  walk(dir);
  return out.sort();
}

/** The code without its comments and string contents (so that a word in a comment is not a use). */
function codeOnly(text: string): string {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/(^|[^:\\])\/\/.*$/gm, "$1")
    .replace(/`(?:\\[\s\S]|[^`\\])*`/g, "``")
    .replace(/"(?:\\.|[^"\\\n])*"/g, '""')
    .replace(/'(?:\\.|[^'\\\n])*'/g, "''");
}

const BROWSER_APIS: Array<[RegExp, string]> = [
  [/\bdocument\s*\./, "document"],
  [/\bwindow\s*\./, "window"],
  [/\blocalStorage\b/, "localStorage"],
  [/\bsessionStorage\b/, "sessionStorage"],
  [/\bindexedDB\b/, "indexedDB"],
  [/\bnew\s+Blob\b/, "Blob"],
  [/\bURL\.createObjectURL\b/, "URL.createObjectURL"],
];

/** What ties one file to the UI or to the browser (empty: nothing). */
export function purityProblems(file: string, root: string): string[] {
  const text = fs.readFileSync(file, "utf8");
  const rel = path.relative(root, file);
  const problems: string[] = [];
  const specifiers = [...text.matchAll(/(?:import|export)\s[^;]*?from\s*["']([^"']+)["']|import\s*\(\s*["']([^"']+)["']\s*\)|import\s*["']([^"']+)["']/g)].map((m) => m[1] ?? m[2] ?? m[3]!);
  const ui = path.join(root, "src/ui");
  for (const s of specifiers) {
    if (s === "preact" || s.startsWith("preact/") || s.startsWith("@preact/")) problems.push(`${rel}: imports ${s}`);
    else if (s.startsWith(".")) {
      const target = path.resolve(path.dirname(file), s);
      if (target === ui || target.startsWith(ui + path.sep)) problems.push(`${rel}: imports UI code (${s})`);
    }
  }
  const code = codeOnly(text);
  for (const [re, name] of BROWSER_APIS) if (re.test(code)) problems.push(`${rel}: uses ${name}`);
  return problems;
}
