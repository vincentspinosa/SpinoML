import { defineConfig } from "playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const indexHtml = path.resolve(root, "dist/index.html");

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 60_000,
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: 0,
  use: {
    // Phase 1 distribution proof: open the built artifact via file://
    baseURL: `file://${indexHtml}`,
    headless: true,
  },
  // Chromium always; Firefox and WebKit for the engine's bit-for-bit check (npx playwright install firefox webkit).
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    { name: "firefox", use: { browserName: "firefox" }, testMatch: /engine-parity/ },
    { name: "webkit", use: { browserName: "webkit" }, testMatch: /engine-parity/ },
  ],
});
