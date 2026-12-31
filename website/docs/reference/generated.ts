/**
 * The Documentation's generated pages: one view per
 * preprocessing function, Overview and Instantiate per model class, and the chart kinds. Names
 * and TypeScript types come from `generated/api.json` (written by `scripts/package-gen.mjs`, checked
 * by `npm run package:gen -- --check`); texts, defaults and ranges from the registries, so the pages
 * never drift from the code.
 */
import "../../../src/pipeline/ops";
import "../../../src/models/specs";
import "../../../src/charts/specs";
import type { ParamSpec } from "../../../src/core/params";
import { getOperation } from "../../../src/pipeline/registry";
import { getAlgorithm } from "../../../src/models/registry";
import { listCharts } from "../../../src/charts/registry";
import { kindsForSource } from "../../../src/workflow/charts";
import { docHref } from "../../pages/docs/reference";
import api from "./generated/api.json";
import { divergencesFor, type ValidationArea } from "../../../src/validation/divergences";
import { sklearnName } from "./sklearn";
import { summaryOf, valuesOf } from "./values";
import { INTROSPECTION, WHEN } from "./model-texts";
import { MODEL_EXAMPLES, OP_EXAMPLES } from "./op-examples";
import { COLUMN_SELECTOR_DETAIL, COLUMN_SELECTOR_FIELDS, FEATURES } from "./shared";
import { containsText, field, opt, req, returns, section, leaf, type ApiBlock, type ApiItem, type DocNode } from "./model";

interface ApiOption {
  name: string;
  ts: string;
}
interface ApiOp {
  id: string;
  fn: string;
  kind: string;
  returns: string;
  hasColumns: boolean;
  options: ApiOption[];
}
interface ApiCategory {
  id: string;
  namespace: string;
  subpath: boolean;
  ops: ApiOp[];
}
interface ApiModel {
  id: string;
  cls: string;
  family: string;
  baseline: boolean;
  params: ApiOption[];
}
export const API = api as { categories: ApiCategory[]; models: ApiModel[] };

const snakeOf = (camel: string) => camel.replace(/(?!^)[A-Z]/g, (c) => `_${c.toLowerCase()}`).toLowerCase();
const human = (name: string) => {
  const s = snakeOf(name).replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};
/** A value as TypeScript writes it. */
export const show = (v: unknown): string => (typeof v === "bigint" ? `"${v.toString()}"` : JSON.stringify(v));

function rangeText(p: ParamSpec): string {
  const lo = p.min !== undefined ? `${p.exclusiveMin ? ">" : "≥"} ${p.min}` : "";
  const hi = p.max !== undefined ? `${p.exclusiveMax ? "<" : "≤"} ${p.max}` : "";
  return [lo, hi].filter(Boolean).join(" and ");
}

/** Where the results differ from the reference library on purpose, and what is not offered. */
function differences(area: ValidationArea, id: string): ApiBlock[] {
  const list = divergencesFor(area, id);
  if (!list.length) return [];
  return [{ id: "differences", title: "Differences from the reference", intro: list.map((d) => `- ${d.topic}${d.kind === "not_supported" ? " (not offered)" : ""}: ${d.detail}`).join("\n"), items: [] }];
}

/** A text of the registries: the operation it names as code (its page is then linked), and no "….". */
const sentence = (text: string) => text.replace(/…\./g, "…").replace(/(?<=To rename one: )rename_column/, "`rename_column`");

/** The format a type of parameter needs, in words. */
function formatOf(p: ParamSpec): string {
  switch (p.type) {
    case "int":
      return "A whole number";
    case "number":
      return "A number";
    case "seed":
      return 'Digits only: a text such as `"42"`, a whole number or a bigint.';
    case "list":
      return p.items === "number" ? "A list of numbers." : "A list of texts.";
    case "column":
      return "The name of a column, or its number from 0.";
    case "columns":
      return "A list of columns: names, or numbers from 0.";
    case "dataset":
      return "A `Dataset`, for the function. In a script, **inputs** names the datasets instead.";
    case "datasets":
      return "A list of `Dataset`, for the function. In a script, **inputs** names the datasets instead.";
    default:
      return "";
  }
}

/** One setting of an operation, a model or a chart (`owner`: its id), as an item. */
export function specItem(o: ApiOption, p: ParamSpec | undefined, owner: string, kind: "parameter" | "option" = "option", sklearn: string | null = null): ApiItem {
  if (!p) throw new Error(`No specification for the setting "${o.name}" of "${owner}".`);
  const summary = (summaryOf(owner, o.name) ?? p.doc ?? p.label ?? human(p.name)).replace(/\.$/, "");
  const range = rangeText(p);
  const format = formatOf(p);
  const bits = [
    range ? `${format} ${range}.` : ["number", "int"].includes(p.type) ? `${format}.` : format,
    p.nullable && !/null/.test(summary) ? "`null` is accepted." : null,
    p.dependsOn ? `Only when **${p.dependsOn.name}** is ${p.dependsOn.values.map((v) => `\`${show(v)}\``).join(" or ")}: refused otherwise.` : null,
    p.reportOnly ? "It changes only what the report shows, not the model." : null,
    sklearn ? `In scikit-learn: ${sklearn}.` : null,
  ].filter(Boolean);
  const list = valuesOf(owner, o.name, p.choices);
  return {
    name: o.name,
    kind,
    type: o.ts,
    required: false,
    ...(p.default !== undefined && !p.type.startsWith("dataset") ? { default: show(p.default) } : {}),
    summary,
    ...(bits.length ? { detail: bits.join(" ") } : {}),
    ...(list ? { values: list } : {}),
  };
}

// ── Operations ────────────────────────────────────────────────────────────

const camel = (id: string) => id.replace(/_([a-z0-9])/g, (_m, x: string) => x.toUpperCase());

/** A category's place in the Documentation. */
export const categoryPath = (c: ApiCategory): string[] => (c.subpath ? ["preprocessing", camel(c.id)] : ["preprocessing"]);

function opImport(c: ApiCategory, names: string): string {
  return `import { ${names} } from "spinoml/preprocessing${c.subpath ? `/${camel(c.id)}` : ""}";`;
}

function opExample(c: ApiCategory, op: ApiOp, viaNamespace = false): string {
  const e = OP_EXAMPLES[op.id];
  if (!e) throw new Error(`No example for the operation "${op.id}" (op-examples.ts).`);
  const out = op.returns === "SplitDatasets" ? "splitDatasets" : "newDataset";
  const call = viaNamespace ? `${c.namespace}.${op.fn}` : op.fn;
  return [
    viaNamespace ? `import * as ${c.namespace} from "spinoml/preprocessing/${camel(c.id)}";` : opImport(c, [op.fn, ...(e.before ? [e.before[0]] : [])].join(", ")),
    `import { Dataset } from "spinoml/data";`,
    "",
    `const rawDataset = await Dataset.load("${e.file ?? "customers.csv"}"${e.target ? `, { target: "${e.target}" }` : ""});`,
    ...(e.other ? [`const otherDataset = await Dataset.load("${e.other}");`] : []),
    ...(e.before ? [`const datedDataset = await ${e.before[0]}(rawDataset, ${e.before[1]});`] : []),
    `const ${out} = await ${call}(${e.before ? "datedDataset" : "rawDataset"}, ${e.options});`,
    `console.log(${out === "splitDatasets" ? "splitDatasets.train.nRows" : (e.shows ?? "newDataset.columns")});`,
  ].join("\n");
}

function columnsItem(op: ApiOp): ApiItem {
  const c = getOperation(op.id).columns!;
  const n = c.noneIsAll ? "1 or more" : c.max === undefined ? `${c.min} or more` : c.min === c.max ? String(c.min) : `${c.min} to ${c.max}`;
  return {
    name: "columns",
    kind: "option",
    type: "ColumnSelectorInput",
    required: false,
    summary: `The columns the step works on: ${n}${c.types ? `, of type ${c.types.map((t) => `\`${t}\``).join(", ")}` : ""}`,
    detail: [c.noneIsAll ? "Without it: every column." : "Without it, no column is chosen: give the columns.", COLUMN_SELECTOR_DETAIL].filter(Boolean).join(" "),
    children: COLUMN_SELECTOR_FIELDS,
  };
}

const FIT_ON: ApiItem = {
  name: "fitOn",
  kind: "option",
  type: '"all"',
  required: false,
  default: '"all"',
  summary: "The rows the step learns from. The function learns from every row",
  values: [{ value: '"all"', doc: "Every row: the only value here. In a `DataScript`, `\"train\"` is accepted too, and is the default" }],
  detail: `To learn from the training rows only, put the step in a \`DataScript\`: see [The split comes first](${docHref("data/preparation", "split-first")}).`,
};

function opNode(c: ApiCategory, op: ApiOp, group?: string): DocNode {
  const spec = getOperation(op.id);
  const byName = new Map(spec.params.map((p) => [p.name, p]));
  const T = `${op.fn[0]!.toUpperCase()}${op.fn.slice(1)}Options`;
  const optionItems = op.options.map((o) => {
    const p = byName.get(o.name);
    return p ? specItem(o, p, op.id) : o.name === "columns" ? columnsItem(op) : FIT_ON;
  });
  return leaf(
    op.fn,
    op.fn,
    `${spec.label}: ${spec.doc.summary}`,
    () => ({
      kind: "function",
      importCode: opImport(c, op.fn),
      intro: [
        `${spec.label}: ${sentence(spec.doc.summary)}`,
        spec.doc.formula ? `Formula: \`${spec.doc.formula.replace(/\.$/, "")}\`.` : "",
        spec.doc.reference ? `Matches \`${spec.doc.reference}\`.` : "",
        sentence(spec.doc.notes ?? ""),
        `In a [DataScript](${docHref("data/DataScript")}), it is the operation \`${op.id}\`, with the same options: \`script.add("${op.id}", { … })\`.`,
        spec.kind === "fitted"
          ? "The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only."
          : spec.kind === "split"
            ? "The step splits the rows: it returns the parts, not one dataset."
            : "",
      ]
        .filter(Boolean)
        .join("\n\n"),
      signature: `function ${op.fn}(data: Dataset, options?: ${T}): Promise<${op.returns}>;`,
      params: [
        req("data", "Dataset", "The dataset the step reads (it is not changed)"),
        opt("options", T, "{}", optionItems.length ? "The step's settings (an omitted one takes its default)" : "No settings: the step has none", optionItems.length ? { children: optionItems } : {}),
      ],
      returns:
        op.returns === "SplitDatasets"
          ? returns("Promise<SplitDatasets>", "The parts of the split", { children: [field("train", "Dataset", "The training part"), field("validation", "Dataset | undefined", "The validation part, when the split makes one"), field("test", "Dataset | undefined", "The test part, when the split makes one")] })
          : returns("Promise<Dataset>", "A new version of the dataset (a new handle; **data** is kept as it was)"),
      blocks: differences("operation", op.id),
      example: opExample(c, op),
    }),
    group,
  );
}

export const CATEGORY_LABEL: Record<string, string> = {
  delete_id: "Delete ID column",
  feature_selection: "Feature selection",
  row_selection: "Row selection",
  one_hot: "One-hot encoding",
  other_encodings: "Other encodings",
  normalization: "Normalization",
  scaling: "Scaling",
  transform: "Transform",
  missing: "Missing values",
  outliers: "Outliers",
  text: "Text",
  dates: "Dates",
  combine: "Combine datasets",
  reshape: "Reshape",
  imbalance: "Class imbalance",
  formula: "New column from a formula",
  split: "Split",
};

/** The preprocessing module's children: a section per sub-module, a view per function of a one-function category. */
export function preprocessingChildren(): DocNode[] {
  return API.categories.flatMap((c): DocNode[] => {
    if (!c.subpath) return c.ops.map((op) => opNode(c, op, CATEGORY_LABEL[c.id] ?? c.id));
    const children = c.ops.map((op) => opNode(c, op));
    const first = c.ops[0]!;
    return [
      section(
        camel(c.id),
        camel(c.id),
        `${CATEGORY_LABEL[c.id] ?? c.id}: ${c.ops.length} functions`,
        () => ({
          kind: "overview",
          importCode: `import * as ${c.namespace} from "spinoml/preprocessing/${camel(c.id)}";`,
          intro: [
            `\`spinoml/preprocessing/${camel(c.id)}\` holds the steps of the category “${CATEGORY_LABEL[c.id] ?? c.id}”, one function each. Every function takes a \`Dataset\` and its options, and returns a new version of the dataset${c.ops.some((o) => o.returns === "SplitDatasets") ? " (the split functions return its parts)" : ""}.`,
            `The same functions are exported by \`spinoml/preprocessing\`, also as the \`${c.namespace}\` namespace object: \`import { ${c.namespace} } from "spinoml/preprocessing"\`.`,
          ].join("\n\n"),
          example: opExample(c, first, true),
        }),
        children,
      ),
    ];
  });
}

// ── Model classes ─────────────────────────────────────────────────────────

export const FAMILY_LABEL: Record<string, string> = {
  classification: "Classification",
  regression: "Regression",
  clustering: "Clustering",
  anomaly: "Anomaly detection",
};

const EXAMPLE_TARGET: Record<string, string> = { classification: '"churned"', regression: '"spending"' };

/** The model classes: Overview and Instantiate each; their shared methods are `Model`'s. */
export function modelClassNodes(): DocNode[] {
  const order = Object.keys(FAMILY_LABEL);
  const byFamily = [...API.models].sort((a, b) => order.indexOf(a.family) - order.indexOf(b.family));
  return byFamily.map((m) => {
    const spec = getAlgorithm(m.id);
    const sup = spec.supports;
    const target = EXAMPLE_TARGET[m.family] ?? "null";
    const params = MODEL_EXAMPLES[m.id]!;
    const supported = [sup.sampleWeight ? "sample weights" : null, sup.classWeight ? "class weights" : null, sup.proba === true ? "probabilities" : sup.proba === "option" ? "probabilities (an option)" : null, sup.decision ? "decision values" : null].filter(Boolean);
    const byName = new Map(spec.params.map((p) => [p.name, p]));
    const paramItems = m.params.map((o) => specItem(o, byName.get(o.name), m.id, "parameter", sklearnName(m.id, o.name)));
    const shared = docHref("models/Model");
    return section(
      m.cls,
      m.cls,
      `${spec.label}${m.baseline ? " (baseline)" : ""}. ${WHEN[m.id]!.replace(/\.$/, "")}`,
      () => ({
        kind: "overview",
        importCode: `import { ${m.cls} } from "spinoml/models";`,
        intro: [
          `\`${m.cls}\` is the model \`${m.id}\`: ${spec.doc.summary.charAt(0).toLowerCase()}${spec.doc.summary.slice(1)}`,
          WHEN[m.id]!,
          spec.doc.reference ? `Matches \`${spec.doc.reference}\`.` : "",
          spec.doc.notes ?? "",
          `Task: ${FAMILY_LABEL[m.family] ?? m.family}.${supported.length ? ` Supports ${supported.join(", ")}.` : ""}`,
          `Create one with its parameters (see Instantiate), then use the methods every model shares, documented once in [Model](${shared}): **train**, **search**, **preflight** and **saveConfig**. Training returns a \`TrainingRun\`; awaiting it gives a \`TrainingResult\`, whose **model** is a \`TrainedModel\` that predicts and saves.`,
        ]
          .filter(Boolean)
          .join("\n\n"),
        blocks: [
          ...(INTROSPECTION[m.id] ? [{ id: "introspection", title: "What it learns", intro: `The fields of **introspection**, in the [TrainingResult](${docHref("models/TrainingResult")}).`, items: INTROSPECTION[m.id]! }] : []),
          ...differences("algorithm", m.id),
        ],
        example:
          m.family === "classification" || m.family === "regression"
            ? [`import { ${m.cls} } from "spinoml/models";`, `import { Dataset } from "spinoml/data";`, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, `const model = new ${m.cls}(${params});`, `const result = await model.train(${target}, trainingDataset, { features });`, `console.log(result.summary);`, `const predictions = await result.model.predict("new_customers.csv");`, `console.log(predictions.predictions);`].join("\n")
            : [`import { ${m.cls} } from "spinoml/models";`, `import { Dataset } from "spinoml/data";`, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, `const model = new ${m.cls}(${params});`, `const result = await model.train(null, trainingDataset, { features });`, `console.log(result.summary);`, `await result.model.save("${m.id}.json");`].join("\n"),
      }),
      [
        leaf("instantiate", "Instantiate", `Create a ${m.cls} with its parameters`, () => ({
          kind: "instantiate",
          importCode: `import { ${m.cls} } from "spinoml/models";`,
          intro: `\`new ${m.cls}(params)\` creates the model, not trained yet. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an \`OptionError\` at once.`,
          signature: `new ${m.cls}(params?: ${m.cls}Params);`,
          params: [opt("params", `${m.cls}Params`, "{}", m.params.length ? "The settings of the model" : "This model has no setting", paramItems.length ? { children: paramItems } : {})],
          properties: [
            { name: "algorithmId", kind: "property", type: "string", summary: `Its id: \`"${m.id}"\`` },
            { name: "label", kind: "property", type: "string", summary: `Its name, to show: ${spec.label}` },
            { name: "params", kind: "property", type: "Readonly<Record<string, unknown>>", summary: "Every parameter with its value, the defaults included" },
            { name: "pausable", kind: "property", type: "boolean", summary: "Whether its training can pause: only an `MLP` trained in epochs" },
            ...(["train", "search", "preflight", "saveConfig"] as const).map((n): ApiItem => ({ name: n, kind: "method", summary: `Shared by every model: see Model › ${n}`, href: docHref(`models/Model/${n}`) })),
          ],
          example: [`import { ${m.cls} } from "spinoml/models";`, "", `const model = new ${m.cls}(${params});`, `console.log(model.params);`].join("\n"),
        })),
      ],
      FAMILY_LABEL[m.family] ?? m.family,
    );
  });
}

// ── Chart kinds (inside Chart › Instantiate) ──────────────────────────────

function chartTs(p: ParamSpec): string {
  switch (p.type) {
    case "number":
    case "int":
      return p.nullable ? "number | null" : "number";
    case "bool":
      return "boolean";
    case "enum":
      return (p.choices ?? []).map((c) => show(c)).join(" | ");
    case "list":
      return p.items === "number" ? "number[]" : "string[]";
    default:
      return p.nullable ? "string | null" : "string";
  }
}

/** The charts `Chart.create` draws, with what each is drawn from and its settings. */
export function chartKinds() {
  const ds = new Set(kindsForSource("dataset").map((s) => s.kind));
  const run = new Set(kindsForSource("run").map((s) => s.kind));
  const out = new Set(kindsForSource("outputs").map((s) => s.kind));
  return listCharts()
    .filter((s) => ds.has(s.kind) || run.has(s.kind))
    .map((s) => ({
      kind: s.kind,
      label: s.label,
      dataset: ds.has(s.kind),
      result: run.has(s.kind),
      outputs: out.has(s.kind),
      columns: s.inputs.columns ?? null,
      groupBy: !!s.inputs.groupBy,
      refits: !!s.refits,
      options: s.options.map((p) => specItem({ name: p.name, ts: chartTs(p) }, p, s.kind)),
      differences: differences("chart", s.kind),
    }));
}

export { containsText };
