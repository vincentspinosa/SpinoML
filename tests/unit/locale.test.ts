import { describe, expect, it } from "vitest";
import en from "../../src/locales/en.json";
import { assertCatalogComplete, t } from "../../src/i18n/translate";

describe("locale skeleton", () => {
  it("en catalog has well-formed keys", () => {
    expect(assertCatalogComplete(en as Record<string, string>)).toEqual([]);
  });

  it("interpolates version", () => {
    expect(t("app.version", { version: "1.0.0" })).toBe("SpinoML 1.0.0");
  });
});
