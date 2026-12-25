/** Build the SDK (without declarations, for speed) before its tests: the worker threads run dist/. */
import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

export default function setup(): void {
  const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  execFileSync(process.execPath, [path.join(dir, "build.mjs"), "--no-dts"], { stdio: "inherit" });
}
