/** Hash router (UI plan U1.1). */
import { describe, expect, it } from "vitest";
import { hrefOf, legacyPageOf, parseHash, pathOf } from "../../src/ui/router";

describe("hash router", () => {
  it("parses hashes, query strings and trailing slashes", () => {
    expect(parseHash("").name).toBe("home");
    expect(parseHash("#").name).toBe("home");
    expect(parseHash("#/").name).toBe("home");
    expect(parseHash("#/train").name).toBe("train");
    expect(parseHash("#/train/").name).toBe("train");
    expect(parseHash("#/data/import?x=1").name).toBe("import");
    expect(parseHash("#/developer/tests").name).toBe("home");
    const nf = parseHash("#/nowhere");
    expect(nf.name).toBe("home");
    expect(nf.notFound).toBe(true);
    expect(parseHash("#/train").notFound).toBeUndefined();
  });
  it("builds links and maps the pre-shell page names", () => {
    expect(pathOf("prepare")).toBe("/data/prepare");
    expect(hrefOf("home")).toBe("#/");
    expect(legacyPageOf("prepare")).toBe("preprocess");
    expect(legacyPageOf("train")).toBe("train");
  });
});
