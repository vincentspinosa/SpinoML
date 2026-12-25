/**
 * Run a standalone Python reference (tests/accuracy/reference/<engine>/<item>.py) with a JSON
 * payload on stdin; the script prints JSON on stdout (Proving scientific accuracy §6.2). A missing
 * reference package is reported as "reference unavailable" (not as a failure of SpinoML).
 */
import { spawnSync, type SpawnSyncOptionsWithStringEncoding, type SpawnSyncReturns } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const REFERENCE_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), "reference");

/** A reference that runs longer than this is stopped and reported as failed (instead of blocking the run). */
const REFERENCE_TIMEOUT_MS = 10 * 60_000;

/**
 * spawnSync("python3", args) with `input` on stdin. The input is written to a temporary file that
 * becomes the child's stdin, rather than piped: on macOS a piped `input` was seen never reaching
 * its end in a full run (the script waited on stdin forever at 0 % CPU), which froze the run.
 */
export function spawnPython(args: string[], input: string, opts: Omit<SpawnSyncOptionsWithStringEncoding, "input" | "stdio" | "encoding"> = {}): SpawnSyncReturns<string> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-ref-"));
  const file = path.join(dir, "stdin.json");
  fs.writeFileSync(file, input);
  const fd = fs.openSync(file, "r");
  try {
    return spawnSync("python3", args, { maxBuffer: 256 * 1024 * 1024, timeout: REFERENCE_TIMEOUT_MS, ...opts, encoding: "utf8", stdio: [fd, "pipe", "pipe"] });
  } finally {
    fs.closeSync(fd);
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

export function runReference<T>(script: string, payload: unknown): T {
  const r = spawnPython([path.join(REFERENCE_DIR, script)], JSON.stringify(payload));
  if (r.error) throw new Error(`reference ${script} did not finish: ${r.error.message}`);
  if (r.status !== 0) {
    if (/No module named|ModuleNotFoundError/.test(r.stderr)) throw new Error(`reference unavailable: ${r.stderr.trim().split("\n").pop()}`);
    throw new Error(`reference ${script} failed:\n${r.stderr || r.stdout}`);
  }
  return JSON.parse(r.stdout, (_k, v) => (v === "inf" ? Infinity : v === "-inf" ? -Infinity : v)) as T;
}
