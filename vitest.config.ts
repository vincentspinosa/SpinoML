import fs from "node:fs";
import { defineConfig } from "vitest/config";

/** Documentation files are bundled as text and images as data URLs by the build (scripts/build.mjs); the same here. */
const docAssets = {
  name: "spinoml-doc-assets",
  load(id: string) {
    if (id.endsWith(".md")) return `export default ${JSON.stringify(fs.readFileSync(id, "utf8"))};`;
    if (id.endsWith(".webp")) return `export default ${JSON.stringify(`data:image/webp;base64,${fs.readFileSync(id).toString("base64")}`)};`;
    return null;
  },
};

export default defineConfig({
  plugins: [docAssets],
  // Preact JSX (UI plan U0); component tests opt into jsdom with `// @vitest-environment jsdom`.
  esbuild: { jsx: "automatic", jsxImportSource: "preact" },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts", "tests/**/*.test.tsx"],
    testTimeout: 60_000,
  },
});
