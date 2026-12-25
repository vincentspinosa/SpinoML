/**
 * Run a standalone Python reference (tests/accuracy/reference/<engine>/<item>.py) with a JSON
 * payload on stdin; the script prints JSON on stdout (Proving scientific accuracy §6.2). A missing
 * reference package is reported as "reference unavailable" (not as a failure of SpinoML).
 */
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const REFERENCE_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), "reference");

export function runReference<T>(script: string, payload: unknown): T {
  const r = spawnSync("python3", [path.join(REFERENCE_DIR, script)], { input: JSON.stringify(payload), encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });
  if (r.status !== 0) {
    if (/No module named|ModuleNotFoundError/.test(r.stderr)) throw new Error(`reference unavailable: ${r.stderr.trim().split("\n").pop()}`);
    throw new Error(`reference ${script} failed:\n${r.stderr || r.stdout}`);
  }
  return JSON.parse(r.stdout, (_k, v) => (v === "inf" ? Infinity : v === "-inf" ? -Infinity : v)) as T;
}
