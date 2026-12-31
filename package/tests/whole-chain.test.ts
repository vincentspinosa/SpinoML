/**
 * The whole chain against scikit-learn: from the raw file to the probabilities. It needs Python with the reference
 * libraries (requirements.lock), as the accuracy tests do.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import path from "node:path";
import { runReference } from "../../tests/accuracy/python";
import { Data, Dataset, type SplitDatasets } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { LogisticRegression } from "../src/models/index";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir } from "./data-helpers";
import { repoRoot } from "./helpers";

let tutorial: Dataset;
let parts: SplitDatasets;
const dir = tmpDir("chain");

beforeAll(async () => {
  tutorial = await Dataset.tutorial();
  parts = (await Data.run(path.join(repoRoot, "tests/fixtures/files/script.json"), tutorial)) as SplitDatasets;
});
afterAll(() => SpinoML.close());

describe("the whole chain, from the raw file to the probabilities", () => {
  it("equals scikit-learn, with the scaler learned on the training rows only; raw rows and prepared rows get the same prediction", async () => {
    const rowOf = (id: string) => Number(id.slice(1)) - 1; // row ids count from 1
    const result = await new LogisticRegression().train("diagnosis", parts.train);
    const onPart = await result.model.predict(parts.validation!);
    const onRaw = await result.model.predict(tutorial);
    const malignant = onPart.classLabels!.indexOf("M");
    const validation = stateOf(parts.validation!).ds.rowIds.map(rowOf);
    expect(onRaw.predictions.length).toBe(569);
    expect(validation.map((i) => onRaw.proba![i])).toEqual([...onPart.proba!]);
    const outputs = JSON.parse(await (await import("node:fs/promises")).readFile(await result.saveOutputs(path.join(dir, "chain_outputs")), "utf8")) as { sets: Array<{ name: string; rowIds: string[] }> };
    const chain = runReference<{ right: number; allRows: number; noScaling: number; classesEqual: boolean }>("e2e/whole_chain.py", {
      raw: path.join(repoRoot, "src/assets/breast-cancer-dataset.csv"),
      validation,
      heldOut: outputs.sets.find((x) => x.name === "test")!.rowIds.map(rowOf),
      proba: onPart.proba!.map((p) => p[malignant]),
    });
    expect(chain.classesEqual).toBe(true);
    // The default tolerance (1e-4, 100 iterations) stops 9e-4 from the exact optimum that the reference computes.
    expect(chain.right).toBeLessThan(2e-3);
    expect(chain.noScaling).toBeGreaterThan(10 * chain.right);
    expect(chain.allRows).toBeGreaterThan(10 * chain.right);
  });
});
