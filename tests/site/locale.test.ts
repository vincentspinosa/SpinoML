/** The texts of the website and of the package are well formed (`npm run check:unused` finds the unused and missing ones). */
import { describe, expect, it } from "vitest";
import packageTexts from "../../src/i18n/en.json";
import siteTexts from "../../website/en.json";
import { t } from "../../website/i18n";

describe("texts", () => {
  it("none is empty, and every {variable} is closed", () => {
    for (const [key, text] of Object.entries({ ...packageTexts, ...siteTexts })) {
      expect(text.trim(), key).not.toBe("");
      expect(text.replace(/\{\w+\}/g, ""), key).not.toMatch(/[{}]/);
    }
  });

  it("fills the variables; a key without a text is given as it is", () => {
    expect(t("site.version", { version: "1.0.0" })).toBe("SpinoML 1.0.0");
    expect(t("no.such.key")).toBe("no.such.key");
  });
});
