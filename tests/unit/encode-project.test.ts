import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import {
  fitModeString,
  fitImputeNumeric,
  transformImputeNumeric,
  transformImputeString,
  fitImputeCategorical,
  missingIndicatorName,
  ImputeError,
} from "../../src/preprocessing/encoding";
import {
  oneHotEncode,
  ONEHOT_HIGH_CARDINALITY,
} from "../../src/preprocessing/encoding";
import {
  fitTransformLabelEncode,
  LabelEncodeError,
} from "../../src/preprocessing/encoding";
import {
  buildProject,
  parseProject,
  buildPipeline,
  parsePipeline,
  openSpinomlBytes,
  PIPELINE_SCHEMA_VERSION,
} from "../../src/project";
import { buildModelFile } from "../../src/models/bundle";
import { zipStore, unzipStore, crc32 } from "../../src/project/zip";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

describe("P-13 imputation mode/constant/indicator", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("mode ties use F-08 order then string order", () => {
    // a and b both appear twice; F-08 order [b, a] → b wins
    const values = ["a", "b", "a", "b", "c"];
    const valid = values.map(() => true);
    expect(fitModeString(values, valid, ["b", "a", "c"])).toBe("b");
    // no order → lexicographic: a < b
    expect(fitModeString(values, valid)).toBe("a");
  });

  it("constant + indicator; all-missing blocks mode", () => {
    const values = [1, 0, 3];
    const valid = [true, false, true];
    const fill = fitImputeNumeric(ex, values, valid, "constant", {
      constant: -1,
    });
    expect(fill).toBe(-1);
    const out = transformImputeNumeric(ex, values, valid, fill);
    expect(out.values[1]).toBe(-1);
    expect(out.indicator).toEqual([false, true, false]);
    expect(missingIndicatorName("x")).toBe("x_missing");

    expect(() =>
      fitModeString(["", ""], [false, false]),
    ).toThrow(ImputeError);

    const cat = transformImputeString(
      ["a", ""],
      [true, false],
      fitImputeCategorical(["a", ""], [true, false], "constant"),
    );
    expect(cat.values[1]).toBe("");
    expect(cat.indicator[1]).toBe(true);
  });

  it("mean fit on train rows only", () => {
    const values = [1, 2, 3, 100];
    const valid = values.map(() => true);
    const fill = fitImputeNumeric(ex, values, valid, "mean", {
      fitRowIndices: [0, 1, 2],
    });
    expect(fill).toBe(2);
  });
});

describe("P-23 one-hot policies", () => {
  async function catDs() {
    return createDataset({
      id: "c",
      rowCount: 4,
      columns: [
        {
          meta: {
            id: "c0",
            name: "color",
            storedType: "Categorical",
            categories: ["red", "blue"],
            identifierLike: false,
          },
          valid: [true, true, false, true],
          values: ["red", "blue", "", "green"],
        },
      ],
    });
  }

  it("factory errors on missing and unknown", async () => {
    const ds = await catDs();
    await expect(oneHotEncode(ds, "c0")).rejects.toThrow(/Missing/);
    const noMiss = await createDataset({
      id: "c",
      rowCount: 2,
      columns: [
        {
          meta: {
            id: "c0",
            name: "color",
            storedType: "Categorical",
            categories: ["red"],
            identifierLike: false,
          },
          valid: [true, true],
          values: ["red", "green"],
        },
      ],
    });
    await expect(oneHotEncode(noMiss, "c0")).rejects.toThrow(/Unknown/);
  });

  it("unknown ignore → all-zero; missing explicit; dropFirst", async () => {
    const ds = await catDs();
    const enc = await oneHotEncode(ds, "c0", {
      unknown: "ignore",
      missing: "explicit",
      dropFirst: false,
    });
    const names = enc.outputNames;
    expect(names).toEqual(["color_red", "color_blue", "color___missing__"]);
    const greenRow = enc.dataset.columns
      .filter((c) => c.meta.name.startsWith("color_"))
      .map((c) => c.values[3]);
    expect(greenRow).toEqual([0, 0, 0]); // unknown ignore
    const missRow = enc.dataset.columns
      .filter((c) => c.meta.name.startsWith("color_"))
      .map((c) => c.values[2]);
    expect(missRow).toEqual([0, 0, 1]);

    const dropped = await oneHotEncode(ds, "c0", {
      unknown: "ignore",
      missing: "explicit",
      dropFirst: true,
    });
    expect(dropped.outputNames[0]).toBe("color_blue");
  });

  it("high-cardinality warning at >50", async () => {
    const cats = Array.from({ length: ONEHOT_HIGH_CARDINALITY + 1 }, (_, i) =>
      `c${i}`,
    );
    const ds = await createDataset({
      id: "h",
      rowCount: 1,
      columns: [
        {
          meta: {
            id: "c0",
            name: "h",
            storedType: "Categorical",
            categories: cats,
            identifierLike: false,
          },
          valid: [true],
          values: ["c0"],
        },
      ],
    });
    const enc = await oneHotEncode(ds, "c0");
    expect(enc.highCardinalityWarning).toMatch(/50/);
  });
});

describe("P-25 label encoding", () => {
  it("allows target and identifier; forbids nominal feature", () => {
    const values = ["yes", "no", "yes"];
    const valid = [true, true, true];
    const tgt = fitTransformLabelEncode(values, valid, {
      role: "target",
      identifierLike: false,
      columnName: "y",
      categoryOrder: ["no", "yes"],
    });
    expect(tgt.values).toEqual([1, 0, 1]);

    const id = fitTransformLabelEncode(["a", "b"], [true, true], {
      role: "identifier",
      identifierLike: true,
      columnName: "id",
    });
    expect(id.values).toEqual([0, 1]);

    expect(() =>
      fitTransformLabelEncode(values, valid, {
        role: "feature",
        identifierLike: false,
        columnName: "color",
      }),
    ).toThrow(LabelEncodeError);
  });
});

describe("F-24 project ZIP + P-33 pipeline", () => {
  it("pipeline schema refuses unknown ops and major mismatch", () => {
    const pipe = buildPipeline([
      { id: "impute_mean", params: { column: "x" } },
      { id: "one_hot" },
    ]);
    expect(pipe.pipelineSchemaVersion).toBe(PIPELINE_SCHEMA_VERSION);
    expect(() => buildPipeline([{ id: "tfidf" }])).toThrow(/Unknown/);
    expect(() =>
      parsePipeline({
        kind: "spinoml-pipeline",
        pipelineSchemaVersion: "2.0.0",
        operations: [],
      }),
    ).toThrow(/major/);
  });

  it("ZIP round-trip with digests; refuses pickle name and tamper", async () => {
    const ds = await createDataset({
      id: "d1",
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
    const pipe = buildPipeline([{ id: "impute_constant" }], { name: "p1" });
    const model = await buildModelFile({
      algorithmId: "linear_regression",
      algorithmState: {
        kind: "linear",
        coef: [1],
        intercept: 0,
        rank: 1,
        fitIntercept: true,
        alpha: 0,
      },
      featureNames: ["x"],
      targetName: "y",
    });

    const { zipBytes, project } = await buildProject({
      name: "demo",
      datasets: { main: ds },
      pipelines: { prep: pipe },
      models: { lr: model },
      extras: { "experiments/e1.json": '{"ok":true}\n' },
      createdAt: "2026-01-01T00:00:00.000Z",
    });
    expect(project.manifest.files.length).toBeGreaterThanOrEqual(3);

    const loaded = await parseProject(zipBytes, "demo.spinoml");
    expect(loaded.datasets.main!.columns[0]!.values).toEqual([1, 2]);
    expect(loaded.pipelines.prep!.operations[0]!.id).toBe("impute_constant");
    expect(loaded.models.lr!.manifest.algorithmId).toBe("linear_regression");

    await expect(parseProject(zipBytes, "evil.pkl")).rejects.toThrow(/Pickle/);

    // Tamper: flip a byte in a payload after rebuild without updating digest
    const entries = unzipStore(zipBytes);
    const dsEntry = entries.find((e) => e.path.startsWith("datasets/"))!;
    dsEntry.data[0] = (dsEntry.data[0]! ^ 0xff) & 0xff;
    // Re-pack with wrong CRC will fail CRC; instead mutate after forging CRC via zipStore of tampered data but keep old manifest digest
    const tamperedZip = zipStore(entries);
    await expect(parseProject(tamperedZip, "demo.spinoml")).rejects.toThrow(
      /mismatch|CRC/i,
    );

    const sniffed = await openSpinomlBytes(zipBytes, "demo.spinoml");
    expect(sniffed.kind).toBe("project");
  });

  it("crc32 smoke", () => {
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
  });
});
