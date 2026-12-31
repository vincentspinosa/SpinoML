/** The worker thread's program (see engine.ts): the built dist/runtime/worker-host.cjs, held by the package. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const workerSource = (): string => fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "../../dist/runtime/worker-host.cjs"), "utf8");
