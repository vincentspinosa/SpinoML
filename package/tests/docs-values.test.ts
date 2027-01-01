/**
 * What the Documentation says, against what the package does: a documented default gives the same result
 * as leaving the option out, a documented value is accepted, another one is refused, and the objects
 * whose TypeScript type is open (`introspection`, `scan`, the values of a chart…) hold the documented fields.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import * as spinoml from "../src/index";
import * as preprocessing from "../src/preprocessing/index";
import { API, chartKinds } from "../../website/docs/reference/generated";
import { CHART_TEXTS } from "../../website/docs/reference/charts-text";
import { INTROSPECTION, WHEN } from "../../website/docs/reference/model-texts";
import { VALUE_DOCS, valuesOf } from "../../website/docs/reference/values";
import { STEP_OPTIONS, SCRIPT_OUTPUT } from "../../website/docs/reference/pages-data";
import { SEARCH_OPTIONS } from "../../website/docs/reference/pages-models";
import { docsTree } from "../../website/docs/reference/tree";
import { findNode, walk, type ApiItem } from "../../website/docs/reference/model";
import * as S from "../../website/docs/reference/shared";
import { getOperation } from "../../src/pipeline/registry";
import { getAlgorithm } from "../../src/models/registry";
import { listCharts } from "../../src/charts/registry";
import { repoRoot } from "./helpers";

const { Dataset } = spinoml;
type Data = spinoml.Dataset;
type Any = any; // eslint-disable-line

/** A value as the Documentation writes it → the value (undefined when it is in words). */
const read = (text: string | undefined): unknown => {
  if (text === undefined) return undefined;
  try {
    return new Function(`"use strict"; return (${text});`)() as unknown;
  } catch {
    return undefined;
  }
};
const names = (items: readonly ApiItem[]) => new Set(items.flatMap((i) => i.name.split(", ")));
const plain = (v: unknown) => JSON.stringify(v, (_k, x: unknown) => (typeof x === "bigint" ? String(x) : x));

let table: Data;
const CSV = "age,income,city,plan,active,joined,kg\n" + Array.from({ length: 60 }, (_, i) => [20 + ((i * 7) % 41), 1000 + ((i * 37) % 97) * 10, ["Paris", "Lyon", "Nice"][i % 3], i % 2 ? "a" : "b", i % 5 ? "yes" : "no", `2024-0${1 + (i % 9)}-1${i % 9}`, i % 7 ? 50 + (i % 13) : ""].join(",")).join("\n");
beforeAll(async () => {
  table = await Dataset.fromText(CSV);
});

describe("the default values", () => {
  const load = (options: object) => Dataset.fromText(CSV, options as never);
  it("reading a file", async () => {
    const without = plain((await load({})).columns) + (await load({})).fingerprint;
    let checked = 0;
    for (const o of S.LOAD_OPTIONS) {
      const value = read(o.default);
      if (value === undefined) continue;
      const d = await load({ [o.name]: value });
      expect(plain(d.columns) + d.fingerprint, o.name).toBe(without);
      checked++;
    }
    expect(checked).toBeGreaterThan(14);
  });

  it("writing a CSV, printing", () => {
    for (const o of S.CSV_OPTIONS) expect(table.toCsvText({ [o.name]: read(o.default) } as never), o.name).toBe(table.toCsvText());
    for (const o of S.PRINT_OPTIONS.filter((x) => x.name !== "output" && read(x.default) !== undefined)) expect(spinoml.formatDataset(table, { [o.name]: read(o.default) } as never), o.name).toBe(spinoml.formatDataset(table));
  });

  it("training, measuring and predicting", async () => {
    const train = (options: object) => new spinoml.LogisticRegression().train("active", table, { features: { include: ["age", "income"] }, ...options });
    const base = await train({});
    const same = async (what: string, options: object) => expect(plain((await train(options)).summary), what).toBe(plain(base.summary));
    for (const o of S.TRAIN_OPTIONS) if (read(o.default) !== undefined && !/^(undefined|\{)/.test(o.default!)) await same(o.name, { [o.name]: read(o.default) });
    await same("protocol", { protocol: { kind: "holdout", test: 0.2, stratify: true, shuffle: true } });
    const fold = async (options: object) => plain((await train({ protocol: options })).summary);
    expect(await fold({ kind: "kfold", nFolds: 5, shuffle: true, refit: true })).toBe(await fold({ kind: "kfold" }));
    expect(await fold({ kind: "repeated_kfold", nRepeats: 3 })).toBe(await fold({ kind: "repeated_kfold" }));
    expect(await fold({ kind: "stratified_kfold", nRepeats: 1 })).toBe(await fold({ kind: "stratified_kfold" }));
    expect(await fold({ kind: "train_val_test", validation: 0.15, test: 0.2 })).toBe(await fold({ kind: "train_val_test" }));
    expect(await fold({ kind: "group_kfold", groupColumn: "joined", shuffle: true })).toBe(await fold({ kind: "group_kfold", groupColumn: "joined" }));
    const perm = async (p: unknown) => plain((await train({ permutationImportance: p })).permutationImportance);
    expect(await perm({ nRepeats: 5, scoring: "auto", seed: "0" })).toBe(await perm(true));
    const out = async (options: object) => plain({ ...(await base.model.predict(table, options as never)).toJSON(), metadata: null });
    for (const o of S.PREDICT_OPTIONS) if (read(o.default) !== undefined) expect(await out({ [o.name]: read(o.default) }), o.name).toBe(await out({}));
    expect(await out({ threshold: 0.5 })).toBe(await out({}));
  });

  it("scripts", async () => {
    const script = (options: object) => plain(new spinoml.DataScript("s").add("scale_standard", { columns: ["age"], ...options } as never).steps);
    for (const o of STEP_OPTIONS) if (read(o.default) !== undefined) expect(script({ [o.name]: read(o.default) }), o.name).toBe(script({}));
    const output = (o: object) => {
      const s = new spinoml.DataScript("s");
      s.output = { mode: "train_test", ...o } as never;
      return plain(s.output);
    };
    for (const o of SCRIPT_OUTPUT) if (read(o.default) !== undefined) expect(output({ [o.name]: read(o.default) }), o.name).toBe(output({}));
    const parts = Object.fromEntries((["train_test", "train_val", "train_val_test"] as const).map((mode) => {
      const s = new spinoml.DataScript("s");
      s.output = { mode };
      return [mode, s.output.percentages];
    }));
    expect(parts).toEqual({ train_test: [80, 20], train_val: [80, 20], train_val_test: [70, 15, 15] });
  });
});

describe("the accepted values", () => {
  const refused = (e: unknown) => e instanceof spinoml.OptionError;
  /** Each value is not refused as an option, and one that is not in the list is. */
  async function list(item: ApiItem, run: (value: unknown) => unknown, wrong: unknown = "not_a_value"): Promise<void> {
    for (const v of item.values!) {
      const error = await Promise.resolve().then(() => run(read(v.value))).then(() => null, (e: unknown) => e);
      expect(refused(error) ? `${item.name} ${v.value}: ${(error as Error).message}` : null).toBeNull();
    }
    await expect(Promise.resolve().then(() => run(wrong)), item.name).rejects.toBeInstanceOf(spinoml.OptionError);
  }
  const by = (items: readonly ApiItem[], name: string) => items.find((i) => i.name === name)!;

  it("reading a file", async () => {
    for (const name of ["encoding", "header", "decimal", "thousands", "dateFormat", "raggedPolicy", "trim"]) if (by(S.LOAD_OPTIONS, name).values) await list(by(S.LOAD_OPTIONS, name), (v) => Dataset.fromText(CSV, { [name]: v, ...(name === "decimal" ? { thousands: null } : name === "thousands" ? { decimal: v === "." ? "," : "." } : {}) } as never));
    await list(by(S.LOAD_OPTIONS, "roles"), (v) => Dataset.fromText(CSV, { roles: { plan: v } } as never));
    await list(by(S.COLUMN_TYPE_OPTION, "type"), (v) => Dataset.fromText(CSV, { columns: [{ name: "plan", type: v, convertFailuresToMissing: true }] } as never));
    for (const name of ["separator", "decimal", "lineEnding"]) await list(by(S.CSV_OPTIONS, name), (v) => table.toCsvText({ [name]: v, ...(name === "decimal" ? { separator: ";" } : {}) } as never));
  });

  it("rules that choose columns", async () => {
    const step = (rule: object) => new spinoml.DataScript("s").add("drop_columns", { columns: { rules: [rule] } } as never);
    await list(by(S.COLUMN_RULE, "types"), (v) => step({ by: "type", types: [v] }));
    await list(by(S.COLUMN_RULE, "roles"), (v) => step({ by: "role", roles: [v] }));
    await list(by(S.COLUMN_RULE, "match"), (v) => step({ by: "name", match: v, value: "a" }));
    await list(by(S.COLUMN_RULE, "op"), (v) => step({ by: "missingPct", op: v, value: 10 }));
    await list(by(S.COLUMN_SELECTOR_FIELDS, "mode"), (v) => new spinoml.DataScript("s").add("drop_columns", { columns: { mode: v, explicit: ["age"] } } as never));
    await list(by(S.COLUMN_SELECTOR_FIELDS, "combine"), (v) => new spinoml.DataScript("s").add("drop_columns", { columns: { explicit: ["age"], combine: v } } as never));
    await list(by(SCRIPT_OUTPUT, "mode"), (v) => ((new spinoml.DataScript("s") as Any).output = { mode: v }));
    await list(by(SCRIPT_OUTPUT, "intermediate"), (v) => ((new spinoml.DataScript("s") as Any).output = { mode: "train_test", intermediate: v }));
    await list(by(STEP_OPTIONS, "fitOn"), (v) => new spinoml.DataScript("s").add("scale_standard", { columns: ["age"], fitOn: v } as never));
  });

  it("training, searching and predicting", async () => {
    const features = { include: ["age", "income"] };
    const PARTS: Record<string, object> = { group_kfold: { groupColumn: "city" }, temporal: { timeColumn: "joined" }, time_series_cv: { timeColumn: "joined" } };
    const sorted = await preprocessing.sortRows(table, { columns: ["joined"] });
    await list(by(S.PROTOCOL, "kind"), (v) => new spinoml.LogisticRegression().train("active", sorted, { features, protocol: { kind: v, ...PARTS[String(v)] } } as never));
    await list(by(S.TRAIN_OPTIONS, "task"), (v) => new spinoml.MLP({ epochs: 1 }).train(v === "regression" ? "kg" : "active", table, { task: v, features, script: new spinoml.DataScript("s").add("drop_rows_missing", { columns: ["kg"] }) } as never));
    const scoring = by(S.PERMUTATION_OPTIONS, "scoring");
    const regression = /regression\)/;
    await list({ ...scoring, values: scoring.values!.filter((v) => !regression.test(v.doc)) }, (v) => new spinoml.LogisticRegression().train("active", table, { features, permutationImportance: { scoring: v } } as never));
    await list({ ...scoring, values: scoring.values!.filter((v) => regression.test(v.doc) || v.value === '"auto"') }, (v) => new spinoml.LinearRegression().train("income", table, { features: { include: ["age"] }, permutationImportance: { scoring: v } } as never));
    await list(by(SEARCH_OPTIONS, "strategy"), (v) => new spinoml.LogisticRegression().search("active", table, { features, spaces: { C: [0.1, 1] }, strategy: v } as never));
    const model = (await new spinoml.LogisticRegression().train("active", table, { features })).model;
    await list(by(S.PREDICT_OPTIONS, "dataState"), (v) => model.predict({ age: 30, income: 1200 }, { dataState: v } as never));
  });

  it("fixData, printing, charts and lists", async () => {
    for (const name of ["rows", "dates", "into"]) await list(by(S.FIX_OPTIONS, name), (v) => spinoml.fixData(table, null, { [name]: v, ...(name === "into" ? {} : { into: "new" }) } as never));
    await list(by(S.FIX_OPTIONS, "ignore"), (v) => spinoml.fixData(table, null, { ignore: [v], into: "new" } as never));
    await list(by(S.PROFILE_PRINT_OPTIONS, "sections"), (v) => spinoml.formatProfile(table, { sections: [v] } as never));
    const page = (path: string) => findNode(docsTree(), path.split("/"))!.node.page();
    await list(page("data/listOperations").params![0]!, (v) => spinoml.listOperations(v as never));
    await list(page("models/listMetrics").params![0]!, (v) => spinoml.listMetrics(v as never));
    await list(page("models/Model/fitting").params![0]!, (v) => spinoml.Model.fitting(v as never, table));
    await list(page("models/describeModel").params![0]!, (v) => spinoml.describeModel(v as never));
    await list(page("charts/listChartKinds").params![0]!, (v) => spinoml.listChartKinds(v as never));
    expect(page("charts/Chart/create").params![0]!.values!.map((v) => read(v.value)).sort()).toEqual(spinoml.listChartKinds().map((k) => k.kind).sort());
  });

  it("the settings of the operations, models and charts", async () => {
    const owners: Array<[string, readonly { name: string; choices?: readonly unknown[] }[]]> = [
      ...API.categories.flatMap((c) => c.ops).map((o) => [o.id, getOperation(o.id).params] as [string, never]),
      ...API.models.map((m) => [m.id, getAlgorithm(m.id).params] as [string, never]),
      ...listCharts().map((c) => [c.kind, c.options] as [string, never]),
    ];
    // A meaning for a value or a setting that no longer exists is an error of this file.
    const stale = Object.entries(VALUE_DOCS).flatMap(([key, meanings]) => {
      const [owner, name] = key.includes(".") ? key.split(".") : [null, key];
      const specs = owners.filter(([o]) => !owner || o === owner).flatMap(([, params]) => params.filter((p) => p.name === name));
      if (!specs.length) return [`${key}: no such setting`];
      const choices = specs.flatMap((s) => s.choices ?? []).map(String);
      return choices.length ? Object.keys(meanings).filter((v) => !choices.includes(v)).map((v) => `${key}: no value ${v}`) : [];
    });
    expect(stale).toEqual([]);
    const parts = valuesOf("date_parts", "parts")!.map((v) => read(v.value) as string);
    const dated = await preprocessing.dateParts(table, { columns: ["joined"], parts });
    expect(dated.nCols).toBe(table.nCols + parts.length);
    await expect(preprocessing.dateParts(table, { columns: ["joined"], parts: ["era"] })).rejects.toThrow(new RegExp(parts.join(".*")));
    const aggregations = valuesOf("group_by", "aggregations")!.map((v) => read(v.value) as string);
    const grouped = await preprocessing.groupBy(table, { columns: ["age"], keys: ["city"], aggregations });
    expect(grouped.nCols).toBe(1 + aggregations.length);
    await expect(preprocessing.groupBy(table, { columns: ["age"], keys: ["city"], aggregations: ["era"] })).rejects.toThrow(/Unknown aggregation/);
  });
});

describe("the fields of the open objects", () => {
  const features = { include: ["age", "income"] };
  /** Every field of the object has its entry; and every entry that is always there, its field. */
  function held(where: string, object: unknown, items: readonly ApiItem[]): void {
    const real = Object.keys(object as object);
    const said = names(items);
    expect(real.filter((k) => !said.has(k)), `${where}: without an entry`).toEqual([]);
    expect(items.filter((i) => !/undefined/.test(i.type ?? "")).flatMap((i) => i.name.split(", ")).filter((k) => !real.includes(k)), `${where}: said, and absent`).toEqual([]);
    for (const i of items) for (const k of i.name.split(", ")) {
      const v = (object as Record<string, unknown>)[k];
      const inner = Array.isArray(v) ? v[0] : v;
      if (i.children && inner && typeof inner === "object" && !/^Record</.test(i.type ?? "")) held(`${where}.${k}`, inner, i.children);
    }
  }

  it("a dataset", () => {
    const properties = findNode(docsTree(), ["data", "Dataset", "instantiate"])!.node.page().properties!;
    held("scan", table.scan, properties.find((p) => p.name === "scan")!.children!.map((c) => (c.name === "resolvedSettings" || c.name === "detections" ? { ...c, children: undefined as never } : c)));
    const profile = table.setTarget("active").profile;
    held("targetFrequencies", profile.targetFrequencies, S.PROFILE.find((p) => p.name === "targetFrequencies")!.children!);
    held("coMissingness", profile.coMissingness, S.PROFILE.find((p) => p.name === "coMissingness")!.children!);
  });

  it("what each model learns", async () => {
    const properties = findNode(docsTree(), ["models", "TrainingResult", "instantiate"])!.node.page().properties!;
    const P: Record<string, object> = { mlp: { epochs: 3 }, random_forest_classifier: { nEstimators: 5, oobScore: true }, random_forest_regressor: { nEstimators: 5, oobScore: true } };
    const variants: Array<[string, object]> = [...API.models.map((m) => [m.id, P[m.id] ?? {}] as [string, object]), ["logistic_regression", { penalty: "none" }], ["ridge", { alphaSelection: "loo" }], ["lasso", { alphaSelection: "cv" }], ["mlp", { optimizer: "lbfgs", epochs: 2, learningRate: 1 }], ["calibrated", { method: "isotonic" }]];
    for (const [id, params] of variants) {
      const family = getAlgorithm(id).family;
      const target = id === "mlp" || family === "classification" ? "active" : family === "regression" ? "income" : null;
      const result = await new spinoml.Model(id, params as Record<string, unknown>).train(target, table, { features: target === "income" ? { include: ["age"] } : features, ...(target ? { permutationImportance: { nRepeats: 1 } } : {}) });
      if (INTROSPECTION[id]) held(id, result.introspection, INTROSPECTION[id]);
      else expect(result.introspection, id).toBeNull();
      for (const name of ["trainingProfile", "permutationImportance", "diagnostics", "history", "protocol"]) {
        const value = (result as Any)[name];
        if (value && name !== "protocol") held(`${id}: ${name}`, value, properties.find((p) => p.name === name)!.children!);
      }
    }
    expect(Object.keys(WHEN).sort()).toEqual(API.models.map((m) => m.id).sort());
  }, 120_000);

  it("the values of each chart", async () => {
    const reg = await new spinoml.LinearRegression().train("income", table, { features: { include: ["age"] } });
    const cls = await new spinoml.LogisticRegression({ penalty: "none" }).train("active", table, { features, permutationImportance: true });
    const mlp = await new spinoml.MLP({ epochs: 3 }).train("active", table, { features });
    const km = await new spinoml.KMeans({ nClusters: 2 }).train(null, table, { features });
    const iso = await new spinoml.IsolationForest({ nEstimators: 10 }).train(null, table, { features });
    const CTX: Record<string, [object, object?]> = {
      histogram: [{ dataset: table }, { columns: ["age"] }], box_grouped: [{ dataset: table }, { columns: ["age"], groupBy: "city" }], scatter_trend: [{ dataset: table }, { columns: ["age", "income"], options: { colorBy: "city", trend: "ols" } }],
      hexbin: [{ dataset: table }, { columns: ["age", "income"] }], correlation_heatmap: [{ dataset: table }], line: [{ dataset: table }, { columns: ["age"], options: { xColumn: "joined" } }], categorical_bars: [{ dataset: table }, { columns: ["city"] }],
      grouped_bars: [{ dataset: table }, { columns: ["city"], groupBy: "plan" }], missing_bars: [{ dataset: table }], pred_vs_actual: [{ result: reg }], residuals_vs_fitted: [{ result: reg }], loss_curve: [{ result: mlp }],
      cluster_scatter: [{ result: km }, { columns: ["age", "income"] }], silhouette: [{ result: km }], elbow: [{ result: km }, { options: { kMax: 3 } }], anomaly_scores: [{ result: iso }], pdp_ice: [{ result: cls }, { columns: ["age"], options: { gridResolution: 5 } }],
    };
    const COMMON = new Set(["kind", "datasetId", "datasetVersion"]);
    for (const k of chartKinds()) {
      const [ctx, request] = CTX[k.kind] ?? [{ result: cls }];
      const chart = await spinoml.Chart.create(k.kind, ctx as never, (request ?? {}) as never);
      const data = Object.fromEntries(Object.entries(chart.data as object).filter(([key]) => !("datasetId" in (chart.data as object) && COMMON.has(key))));
      held(k.kind, data, CHART_TEXTS[k.kind]!.data);
    }
  }, 120_000);

  it("the settings said by a chart's page are those of its options", () => {
    for (const { node } of walk(docsTree())) {
      const p = node.page();
      if (p.kind === "chart") expect(p.blocks!.find((b) => b.id === "options")!.items.map((i) => i.name).sort()).toEqual(listCharts().find((c) => c.kind === node.id)!.options.map((o) => o.name).sort());
    }
  });
});

describe("the formulas written in the sentences", () => {
  it("each one can be computed, and is true for the row that it describes", async () => {
    const data = await Dataset.fromText([
      "age,income,price,quantity,text column,city,country,day,when,paid,user",
      "20,1200,2,3,value,Paris,FR,2024-12-31,2024-12-31T18:30:00,yes,1234567890123456789",
      "16,2400,4,5,other,Lyon,BE,2024-12-30,2024-12-31T18:30:01,no,1234567890123456790",
    ].join("\n"));
    const text = ["formula", "rowSelection"].map((f) => fs.readFileSync(path.join(repoRoot, `package/llms/preprocessing/${f}.md`), "utf8")).join("\n");
    const formulas = new Set(text.match(/\[[a-z ]+\] [=<>!*/+-]+ (?:"[^"]*"|\d+|\[[a-z ]+\])(?: and \[[a-z ]+\] [=<>!]+ (?:"[^"]*"|\d+))*/g));
    expect(formulas.size).toBeGreaterThanOrEqual(10);
    for (const formula of formulas) {
      const [first, second] = (await preprocessing.expression(data, { formula, name: "result" })).rows().map((r) => Number(r.result));
      expect(first, formula).toBeGreaterThanOrEqual(1);
      if (/[=<>]/.test(formula)) expect(second, formula).toBe(0);
    }
  });
});

describe("how much data fits", () => {
  it("the tables that the Documentation gives are those that `npm run limits` tries, and every page gives the same limit", async () => {
    type Sizes = Record<"read" | "linear" | "logistic" | "wide" | "fix" | "forest", { rows: number; columns: number }>;
    const { SIZES } = (await import(pathToFileURL(path.join(repoRoot, "scripts/limits.mjs")).href)) as { SIZES: Sizes };
    const text = (file: string) => fs.readFileSync(path.join(repoRoot, file), "utf8");
    const page = text("website/docs/en/integrate/performance.md");
    const table = (s: { rows: number; columns: number }) => `${s.rows >= 1e6 ? `${s.rows / 1e6} million` : s.rows.toLocaleString("en")} rows, ${s.columns} columns`;
    expect(new Set(page.match(/[\d.,]+( million)? rows, \d+ columns/g))).toEqual(new Set(Object.values(SIZES).map(table)));
    const values = (s: { rows: number; columns: number }) => (s.rows * s.columns) / 1e6;
    expect([values(SIZES.logistic), values(SIZES.wide)]).toEqual([values(SIZES.linear), values(SIZES.linear)]);
    for (const file of ["README.md", "package/README.md", "website/en.json", "website/docs/en/install.md", "website/docs/en/integrate/performance.md"]) {
      expect(text(file), file).toContain(`${values(SIZES.linear)} million values`);
      if (!file.endsWith("performance.md")) expect(text(file), file).toContain(`${SIZES.linear.rows / 1e6} million rows and ${SIZES.linear.columns} columns`);
    }
    expect(page).toContain(`and on ${values(SIZES.fix)} million for **fixData**`);
  });
});
