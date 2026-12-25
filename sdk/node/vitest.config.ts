import { defineConfig } from "vitest/config";

/** SDK tests (Node only). The global setup builds the package first: the worker threads run dist/. */
export default defineConfig({
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    globalSetup: ["tests/global-setup.ts"],
    testTimeout: 120_000,
    hookTimeout: 120_000,
  },
});
