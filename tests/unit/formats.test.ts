/** The types of SpinoML files, and the check of a file's type. */
import fs from "node:fs";
import { describe, expect, it } from "vitest";
import { formatOf, modelJsonText, readArtifact, ArtifactTypeError } from "../../src/registry/formats";
import { parseModelFile } from "../../src/models/bundle";

const script = { format: "spinoml-script", formatVersion: "1.0.0", id: "s1", name: "S", steps: [], output: { mode: "full", percentages: [100], stratifyBy: false, seed: "0" } };
const chart = { format: "spinoml-chart", version: 1, kind: "histogram", columns: ["x"], groupBy: null, options: {} };

describe("formats", () => {
  it("a file of another type is refused with a clear message", () => {
    expect(readArtifact(JSON.stringify(script), ["script"]).items[0]!.format).toBe("spinoml-script");
    expect(() => readArtifact(JSON.stringify(chart), ["script"])).toThrow(/This file is a plot, not a preprocessing script/);
    expect(() => readArtifact("{}", ["script"])).toThrow(/not written by SpinoML/);
    expect(() => readArtifact("not json", ["plot"])).toThrow(ArtifactTypeError);
  });

  it("model files are plain JSON with format first, read by the model reader", async () => {
    const text = modelJsonText(await parseModelFile(fs.readFileSync("tests/fixtures/files/logistic_regression_model.json", "utf8")));
    expect(Object.keys(JSON.parse(text))[0]).toBe("format");
    expect(formatOf(JSON.parse(text))).toBe("spinoml-model");
    await expect(parseModelFile(text, "m.json")).resolves.toBeTruthy();
    // One format exists: a file that says another version, or that lacks its details, is refused.
    await expect(parseModelFile(text.replaceAll('"1.0.0"', '"9.0.0"'), "m.json")).rejects.toThrow(/version 9\.0\.0/);
    const { details: _details, ...without } = JSON.parse(text);
    await expect(parseModelFile(JSON.stringify(without), "m.json")).rejects.toThrow(/missing/);
  });
});
