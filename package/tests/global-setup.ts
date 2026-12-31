/**
 * Builds the package (without the type declarations, for speed) before its tests: they run the built
 * files. The build that was there is put aside and comes back at the end, so running the tests never
 * changes what would be published.
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export default function setup(): () => void {
  const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const dist = path.join(dir, "dist");
  const aside = path.join(dir, ".dist-aside");
  // Already there: a run was interrupted before its end, and `dist` is that run's build.
  if (fs.existsSync(dist) && !fs.existsSync(aside)) fs.renameSync(dist, aside);
  execFileSync(process.execPath, [path.join(dir, "build.mjs"), "--no-dts"], { stdio: "inherit" });
  return () => {
    if (!fs.existsSync(aside)) return;
    fs.rmSync(dist, { recursive: true, force: true });
    fs.renameSync(aside, dist);
  };
}
