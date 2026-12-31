import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

/** Texts, drawings and the tutorials' scripts are bundled as text by the build (scripts/build.mjs); the same here. */
const docAssets = {
  name: "spinoml-doc-assets",
  load(id: string) {
    if (id.endsWith(".jpg")) return `export default ${JSON.stringify(`data:image/jpeg;base64,${fs.readFileSync(id).toString("base64")}`)};`;
    if (id.endsWith(".md") || id.endsWith(".svg") || id.endsWith("/examples/landing.mjs") || (id.includes("/examples/tutorials/") && !id.endsWith(".json"))) return `export default ${JSON.stringify(fs.readFileSync(id, "utf8"))};`;
    return null;
  },
};

/**
 * The accuracy tests start `python3`: that of the .venv folder when there is one, because the Python of the system
 * has no reference library. `npm run accuracy` chooses its Python itself (it gives SPINOML_VALIDATION_DIR), and so
 * does a terminal where an environment is active (VIRTUAL_ENV).
 */
const root = path.dirname(fileURLToPath(import.meta.url));
const venv = [".venv/bin", ".venv/Scripts"].map((p) => path.join(root, p)).find((p) => fs.existsSync(p));
if (venv && !process.env.SPINOML_VALIDATION_DIR && !process.env.VIRTUAL_ENV) process.env.PATH = `${venv}${path.delimiter}${process.env.PATH ?? ""}`;

export default defineConfig({
  plugins: [docAssets],
  // Preact JSX; component tests opt into jsdom with `// @vitest-environment jsdom`.
  esbuild: { jsx: "automatic", jsxImportSource: "preact" },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts", "tests/**/*.test.tsx"],
    testTimeout: 60_000,
  },
});
