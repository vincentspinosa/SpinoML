import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

/** One test compares with scikit-learn: its Python is that of the .venv folder when there is one, as in ../vitest.config.ts. */
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const venv = [".venv/bin", ".venv/Scripts"].map((p) => path.join(root, p)).find((p) => fs.existsSync(p));
if (venv && !process.env.VIRTUAL_ENV) process.env.PATH = `${venv}${path.delimiter}${process.env.PATH ?? ""}`;

/** Tests of the package (Node only). The global setup builds the package first: the worker threads run dist/. */
export default defineConfig({
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    globalSetup: ["tests/global-setup.ts"],
    // For a slow computer: GitHub's machines take up to six times longer than a recent one.
    testTimeout: 300_000,
    hookTimeout: 300_000,
  },
});
