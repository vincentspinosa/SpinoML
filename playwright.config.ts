import { defineConfig } from "playwright/test";

/** The tests of the built website (dist/index.html), in Chromium. */
export default defineConfig({
  testDir: "tests/site",
  testMatch: "*.spec.ts",
  timeout: 60_000,
  forbidOnly: !!process.env.CI,
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
});
