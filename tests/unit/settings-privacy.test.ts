import { describe, expect, it } from "vitest";
import { createDataset } from "../../src/dataset/canonical";
import {
  FACTORY_CELL_WARN_PRODUCT,
  FACTORY_MEMORY_WARN_BYTES,
  FACTORY_SEED,
  columnPayloadBytes,
  createSettingsState,
  estimateMemoryBytes,
  evaluateResourceWarning,
  resetSeedToFactory,
  resetThresholdsToFactory,
  storageWidthBytes,
  validityBitsetBytes,
} from "../../src/settings/defaults";
import {
  COMPUTATION_PAGES,
  isComputationPage,
  isWasmAllowedPage,
  knownFixForCause,
} from "../../src/app/wasm-gate";
import { legalText } from "../../src/legal/content";
import { ENGINE_ID, APP_VERSION } from "../../src/engine/types";

describe("F-32 / F-33 resource estimates", () => {
  it("uses locked factory thresholds and seed 0", () => {
    const s = createSettingsState();
    expect(s.defaultSeed).toBe(FACTORY_SEED);
    expect(FACTORY_SEED).toBe(0n);
    expect(s.thresholds.memoryWarnBytes).toBe(FACTORY_MEMORY_WARN_BYTES);
    expect(FACTORY_MEMORY_WARN_BYTES).toBe(512 * 1024 * 1024);
    expect(s.thresholds.cellWarnProduct).toBe(FACTORY_CELL_WARN_PRODUCT);
    expect(FACTORY_CELL_WARN_PRODUCT).toBe(20_000_000);
  });

  it("estimates payload + aligned validity bitsets (F-33)", async () => {
    expect(storageWidthBytes("Float")).toBe(8);
    expect(validityBitsetBytes(1)).toBe(8);
    expect(validityBitsetBytes(65)).toBe(16);

    const ds = await createDataset({
      id: "e",
      rowCount: 4,
      columns: [
        {
          meta: {
            id: "c0",
            name: "x",
            storedType: "Float",
            identifierLike: false,
          },
          valid: [true, true, true, true],
          values: [1, 2, 3, 4],
        },
        {
          meta: {
            id: "c1",
            name: "t",
            storedType: "Text",
            identifierLike: false,
          },
          valid: [true, false, true, true],
          values: ["ab", "", "c", "dé"],
        },
      ],
    });
    const floatCol = ds.columns[0]!;
    expect(columnPayloadBytes(floatCol, 4)).toBe(32);
    const est = estimateMemoryBytes(ds, 0);
    expect(est.payloadBytes).toBeGreaterThan(32);
    expect(est.validityBytes).toBe(validityBitsetBytes(4) * 2);
    expect(est.bytes).toBe(est.payloadBytes + est.validityBytes);
    expect(est.cellProduct).toBe(4 * 1);
  });

  it("warns without blocking when F-32 thresholds trip", async () => {
    const ds = await createDataset({
      id: "w",
      rowCount: 2,
      columns: [
        {
          meta: {
            id: "c0",
            name: "x",
            storedType: "Float",
            identifierLike: false,
          },
          valid: [true, true],
          values: [1, 2],
        },
      ],
    });
    const state = createSettingsState();
    state.thresholds.cellWarnProduct = 1;
    const warn = evaluateResourceWarning(ds, state.thresholds);
    expect(warn.cells).toBe(true);
    expect(warn.memory).toBe(false);

    state.thresholds.memoryWarnBytes = 1;
    const warnMem = evaluateResourceWarning(ds, state.thresholds);
    expect(warnMem.memory).toBe(true);

    resetThresholdsToFactory(state);
    resetSeedToFactory(state);
    expect(state.thresholds.memoryWarnBytes).toBe(FACTORY_MEMORY_WARN_BYTES);
    expect(state.defaultSeed).toBe(0n);
  });
});

describe("Wasm gate and allowed pages", () => {
  it("blocks computation pages; allows landing/settings/privacy/docs/history", () => {
    for (const p of COMPUTATION_PAGES) {
      expect(isComputationPage(p)).toBe(true);
      expect(isWasmAllowedPage(p)).toBe(false);
    }
    expect(isWasmAllowedPage("home")).toBe(true);
    expect(isWasmAllowedPage("settings")).toBe(false);
    expect(isWasmAllowedPage("privacy")).toBe(true);
    expect(isWasmAllowedPage("docs")).toBe(true);
  });

  it("gives a known fix only for known causes", () => {
    expect(knownFixForCause("WebAssembly global is undefined.")).toBeTruthy();
    expect(knownFixForCause("Something unfamiliar happened.")).toBeNull();
  });
});

describe("Privacy Policy (F-54, MVP M8.1)", () => {
  it("states that no personal data is collected and nothing leaves the device", () => {
    const text = legalText("privacy");
    expect(text).toMatch(/collects no personal data/);
    expect(text).toMatch(/never sent anywhere/);
    expect(text).toMatch(/no analytics/);
    expect(text).toMatch(/CNIL/);
    expect(text.toLowerCase()).not.toMatch(/we sell|third-party cloud training/);
  });
});
