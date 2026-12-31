/**
 * Python references with golden outputs.
 *
 * The reference scripts live in tests/accuracy/reference/<engine>/<suite>/NN.py; `py()` reads one
 * (filling its {{name}} placeholders). Every run goes through `pyRef` / `pySpawn`, which also keep
 * golden outputs in tests/accuracy/golden/<suite>.json, keyed by a hash of the script and its payload:
 *
 * - default: run Python; when Python or a reference package is missing, use the golden output;
 * - SPINOML_GOLDEN=use: never run Python, use the golden outputs (`npm run accuracy -- --golden`);
 * - SPINOML_GOLDEN=write: run Python and rewrite the golden files (`npm run accuracy -- --write-golden`,
 *   on a full run: a suite's golden file is rewritten with the outputs that run asked for).
 */
import { type SpawnSyncReturns } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect } from "vitest";
import { spawnPython } from "./python";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const REFERENCE_DIR = path.join(HERE, "reference");
export const GOLDEN_DIR = path.join(HERE, "golden");

/** A reference script (path under tests/accuracy/reference), with its {{name}} placeholders filled. */
export function py(rel: string, vars: Record<string, string | number> = {}): string {
  let s = fs.readFileSync(path.join(REFERENCE_DIR, rel), "utf8");
  for (const [k, v] of Object.entries(vars)) s = s.split(`{{${k}}}`).join(String(v));
  const left = /\{\{[A-Za-z0-9_]+\}\}/.exec(s);
  if (left) throw new Error(`${rel}: placeholder ${left[0]} not filled`);
  return s;
}

const MISSING = /No module named|ModuleNotFoundError|ENOENT/;
const written = new Map<string, Record<string, string>>();

function suiteName(): string {
  const p = expect.getState().testPath;
  if (!p) throw new Error("pyRef: no current test file");
  return path.basename(p).replace(/\.test\.tsx?$/, "");
}

function goldenFile(suite: string): string {
  return path.join(GOLDEN_DIR, `${suite}.json`);
}

const stored = new Map<string, Record<string, string>>(); // read once: a writing run replaces the files
function readGolden(suite: string): Record<string, string> {
  const f = goldenFile(suite);
  if (!stored.has(suite)) stored.set(suite, fs.existsSync(f) ? (JSON.parse(fs.readFileSync(f, "utf8")) as Record<string, string>) : {});
  return stored.get(suite)!;
}

function keyOf(script: string, input: string): string {
  return createHash("sha256").update(script).update("\0").update(input).digest("hex").slice(0, 24);
}

function keep(suite: string, key: string, stdout: string): void {
  readGolden(suite);
  const all = written.get(suite) ?? {};
  all[key] = stdout;
  written.set(suite, all);
  fs.mkdirSync(GOLDEN_DIR, { recursive: true });
  fs.writeFileSync(goldenFile(suite), JSON.stringify(Object.fromEntries(Object.entries(all).sort()), null, 0) + "\n");
}

/** Run `python3 -c script` with `input` on stdin, through the golden files (see the header). */
export function pySpawn(script: string, opts: { input?: string; encoding?: string; maxBuffer?: number; env?: NodeJS.ProcessEnv } = {}): Pick<SpawnSyncReturns<string>, "status" | "stdout" | "stderr"> {
  const input = opts.input ?? "";
  const suite = suiteName();
  const key = keyOf(script, input);
  const mode = process.env.SPINOML_GOLDEN ?? "";
  const golden = () => {
    const g = readGolden(suite)[key];
    if (g === undefined) return { status: 1, stdout: "", stderr: `reference unavailable: no golden output for this case in tests/accuracy/golden/${suite}.json (No module named python3)` };
    return { status: 0, stdout: g, stderr: "" };
  };
  if (mode === "use") return golden();
  const r = spawnPython(["-c", script], input, { maxBuffer: opts.maxBuffer ?? 256 * 1024 * 1024, ...(opts.env ? { env: opts.env } : {}) });
  if (r.error || (r.status !== 0 && MISSING.test(r.stderr ?? ""))) {
    const g = golden();
    if (mode === "write" && g.status === 0) keep(suite, key, g.stdout); // this machine lacks the reference: its golden output stays
    return g.status === 0 ? g : { status: 1, stdout: "", stderr: (r.stderr || String(r.error)) + "\n" + g.stderr };
  }
  if (mode === "write" && r.status === 0) keep(suite, key, r.stdout);
  return { status: r.status, stdout: r.stdout, stderr: r.stderr };
}

/** Run a Python reference with a JSON payload on stdin and parse the JSON it prints. */
export function pyRef<T>(script: string, payload: unknown = {}): T {
  const r = pySpawn(script, { input: JSON.stringify(payload) });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout) as T;
}

/** Max absolute difference between two equal-length numeric arrays. */
export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) {
    throw new Error(`length mismatch ${a.length} vs ${b.length}`);
  }
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
  return m;
}
