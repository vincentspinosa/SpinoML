/** Programs of their own on the built package, for the tests of the memory. */
import { execFileSync } from "node:child_process";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { repoRoot } from "./helpers";

/** Runs `code` in a new program, where `S` is the package, `file` a path, and `used()` the memory in use. Returns what it prints, as JSON. */
export function runProgram<T>(file: string, code: string, flags: string[] = []): T {
  const program = `
    const S = await import(${JSON.stringify(pathToFileURL(path.join(repoRoot, "package/dist/index.js")).href)});
    const file = ${JSON.stringify(file)};
    const used = () => { for (let i = 0; i < 4; i++) gc(); return process.memoryUsage().heapUsed; };
    ${code}
    process.exit(0);`;
  return JSON.parse(execFileSync(process.execPath, ["--expose-gc", ...flags, "--input-type=module", "-e", program], { encoding: "utf8", timeout: 120_000 })) as T;
}

/** In such a program: `all` holds the worker threads that were made, `living` those that run, `sent` counts the messages by type. */
export const FOLLOW_THREADS = `
    const wt = (await import("node:worker_threads")).default;
    const { syncBuiltinESMExports } = await import("node:module");
    const all = [], living = new Set(), sent = {};
    let most = 0;
    const Base = wt.Worker;
    wt.Worker = class extends Base {
      constructor(...a) { super(...a); all.push(this); living.add(this); most = Math.max(most, living.size); this.once("exit", () => living.delete(this)); }
      postMessage(m, ...more) { if (m && m.type) sent[m.type] = (sent[m.type] ?? 0) + 1; return super.postMessage(m, ...more); }
    };
    syncBuiltinESMExports();`;
