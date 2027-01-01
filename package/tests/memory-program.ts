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
  return JSON.parse(execFileSync(process.execPath, ["--expose-gc", ...flags, "--input-type=module", "-e", program], { encoding: "utf8", timeout: 240_000 })) as T;
}

/** In such a program: `all` holds the worker threads that were made, `living` those that run, `sent` counts the messages by type. */
export const FOLLOW_THREADS = `
    const wt = (await import("node:worker_threads")).default;
    const { syncBuiltinESMExports } = await import("node:module");
    const all = [], living = new Set(), sent = {};
    let most = 0;
    const Base = wt.Worker;
    wt.Worker = class extends Base {
      constructor(...a) { super(...a); if (!a[1]?.workerData?.cancel) return; all.push(this); living.add(this); most = Math.max(most, living.size); this.once("exit", () => living.delete(this)); }
      postMessage(m, ...more) { if (m && m.type) sent[m.type] = (sent[m.type] ?? 0) + 1; return super.postMessage(m, ...more); }
    };
    syncBuiltinESMExports();`;

/** The MB that Node.js keeps for new objects, from what a thread says: 48 (or 46.5), 192 (or 186). */
export const keptMB = (said: number): number => 3 * 2 ** Math.ceil(Math.log2(said / 3));

/** In such a program: `await fillMemory(20)` leaves 20 MB for its data, and `await freeMemory()` gives all back. */
export const FILL_MEMORY = `
    const rest = (ms) => new Promise((r) => setTimeout(r, ms));
    let kept = [];
    const fillMemory = async (left) => {
      const thread = new (await import("node:worker_threads")).Worker("setTimeout(() => {}, 1000)", { eval: true });
      await new Promise((r) => thread.once("online", r));
      const limit = (await import("node:v8")).getHeapStatistics().heap_size_limit - (${keptMB})(thread.resourceLimits.maxYoungGenerationSizeMb) * 1048576;
      for (let k = Math.floor((limit - left * 1e6 - used()) / 800016); k > 0; k--) {
        kept.push(new Array(100000).fill(null));
        if (k % 12 === 0) await rest(20); // Slowly: Node.js stops a program that only cleans its memory.
      }
      await rest(200);
    };
    const freeMemory = async () => { kept = []; await rest(1000); };`;
