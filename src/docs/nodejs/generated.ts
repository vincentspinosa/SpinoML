/**
 * The NodeJS Documentation's generated views (SDK Implementation, Step 14, B T7): one view per
 * preprocessing function, Overview and Instantiate per model class, and the chart kinds. Names
 * and TypeScript types come from `generated/api.json` (written by `scripts/sdk-gen.mjs`, checked
 * by `npm run sdk:gen -- --check`); texts, defaults and ranges from the registries, so the pages
 * never drift from the code.
 */
import "../../pipeline/ops";
import "../../models/specs";
import "../../charts/specs";
import type { ParamSpec } from "../../core/params";
import { getOperation } from "../../pipeline/registry";
import { getAlgorithm } from "../../models/registry";
import { listCharts } from "../../charts/registry";
import { kindsForSource } from "../../app-core/charts";
import { docHref, nodeDocHref } from "../../ui/pages/docs/reference";
import api from "./generated/api.json";
import { containsText, field, opt, req, returns, section, leaf, type ApiItem, type DocNode } from "./model";

interface ApiOption {
  name: string;
  engine: string | null;
  ts: string;
}
interface ApiOp {
  id: string;
  fn: string;
  kind: string;
  returns: string;
  has_columns: boolean;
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

/** The format a type of parameter needs, in words. */
function formatOf(p: ParamSpec): string {
  switch (p.type) {
    case "int":
      return "A whole number.";
    case "seed":
      return 'Digits only: a string such as `"42"`, a number or a bigint.';
    case "list":
      return p.items === "number" ? "An array of numbers." : "An array of strings.";
    case "column":
      return "A column name, or its 0-based index.";
    case "columns":
      return "An array of column names (or 0-based indexes).";
    case "dataset":
      return "A `Dataset` (loaded with `Dataset.load`, for example).";
    case "datasets":
      return "An array of `Dataset` objects.";
    default:
      return "";
  }
}

/** One parameter of an operation, a model or a chart, as an item. */
export function specItem(o: ApiOption, p: ParamSpec | undefined, kind: "parameter" | "option" = "option"): ApiItem {
  if (!p) return { name: o.name, kind, type: o.ts, required: false, summary: human(o.name) };
  const summary = `${p.doc ?? p.label ?? human(p.name)}`.replace(/\.$/, "");
  const bits = [
    p.label && p.doc ? `*${p.label}* in the No-Code form.` : null,
    formatOf(p),
    rangeText(p) ? `Range: ${rangeText(p)}.` : null,
    p.nullable ? "`null` is accepted." : null,
    p.dependsOn ? `Applies only when **${snakeOf(p.dependsOn.name)}** is ${p.dependsOn.values.map((v) => `\`${show(v)}\``).join(" or ")}.` : null,
    p.reportOnly ? "Changes only what the report shows, not the fitted model (it is never searched)." : null,
  ].filter(Boolean);
  return {
    name: o.name,
    kind,
    type: o.ts,
    required: false,
    ...(p.default !== undefined ? { default: show(p.default) } : {}),
    summary,
    ...(bits.length ? { detail: bits.join(" ") } : {}),
    ...(p.choices ? { values: p.choices.map((c) => `\`${show(c)}\``) } : {}),
  };
}

// ── Example data: one fictional file, the same everywhere ─────────────────

const NUMERIC = ["age", "income"];
function exampleColumns(op: ApiOp): string[] {
  const c = getOperation(op.id).columns;
  const types = c?.types ?? [];
  const one = (c?.max ?? 2) < 2;
  const pick = types.includes("Date") || types.includes("Datetime") ? ["signup_date", "last_visit"] : types.includes("Text") && !types.includes("Float") ? ["comment", "city"] : types.includes("Categorical") && !types.includes("Float") ? ["city", "plan"] : NUMERIC;
  return one ? pick.slice(0, 1) : pick;
}

function exampleValue(o: ApiOption, p: ParamSpec | undefined): string | null {
  if (o.engine === null) return null;
  if (!p) return null;
  if (p.type === "dataset") return "other_dataset";
  if (p.type === "datasets") return "[other_dataset]";
  if (p.type === "column") return `"plan"`;
  if (p.type === "columns") return `["plan"]`;
  if (p.default === undefined || p.default === null || p.dependsOn) return null;
  if (p.type === "list" && Array.isArray(p.default) && !p.default.length) return p.items === "number" ? "[1, 2]" : `["id"]`;
  if (p.type === "string" && p.default === "") return null;
  return show(p.default);
}

function opImport(c: ApiCategory, names: string): string {
  return `import { ${names} } from "spinoml/preprocessing${c.subpath ? `/${c.id}` : ""}";`;
}

function opExample(c: ApiCategory, op: ApiOp, viaNamespace = false): string {
  const spec = getOperation(op.id);
  const byEngine = new Map(spec.params.map((p) => [p.name, p]));
  const entries: string[] = [];
  if (op.has_columns) entries.push(`columns: [${exampleColumns(op).map((c) => JSON.stringify(c)).join(", ")}]`);
  let needsOther = false;
  for (const o of op.options) {
    const p = o.engine ? byEngine.get(o.engine) : undefined;
    const v = exampleValue(o, p);
    if (v === null) continue;
    if (v.includes("other_dataset")) needsOther = true;
    if (entries.length < 4 || v.includes("other_dataset")) entries.push(`${o.name}: ${v}`);
  }
  const out = op.returns === "SplitDatasets" ? "split_datasets" : "new_dataset";
  const call = viaNamespace ? `${c.namespace}.${op.fn}` : op.fn;
  const lines = [viaNamespace ? `import * as ${c.namespace} from "spinoml/preprocessing/${c.id}";` : opImport(c, op.fn), `import { Dataset } from "spinoml/data";`, "", `const raw_dataset = await Dataset.load("customers.csv");`];
  if (needsOther) lines.push(`const other_dataset = await Dataset.load("orders.csv");`);
  lines.push(`const ${out} = await ${call}(raw_dataset${entries.length ? `, { ${entries.join(", ")} }` : ""});`);
  lines.push(out === "split_datasets" ? `console.log(split_datasets.train.n_rows);` : `console.log(new_dataset.columns);`);
  return lines.join("\n");
}

function columnsItem(op: ApiOp): ApiItem {
  const c = getOperation(op.id).columns!;
  const n = c.max === undefined ? `${c.min} or more` : c.min === c.max ? String(c.min) : `${c.min} to ${c.max}`;
  return {
    name: "columns",
    kind: "option",
    type: "ColumnSelectorInput",
    required: false,
    summary: `The columns the step applies to: ${n} column(s)${c.types ? ` of type ${c.types.join(", ")}` : ""}`,
    detail: [
      'An array of column names or 0-based indexes (`["age", "income"]`, `[0, 3]`), or a column selector: `{ mode: "include" | "exclude", explicit: [...], rules: [...], combine: "any" | "all" }`, as the No-Code column picker builds it; for example \`{ rules: [{ by: "type", types: ["numeric"] }] }\` picks every numeric column. Omitted: the step\'s default selection, which is empty for most steps: give the columns.',
      c.refusesMissing ? "The columns must have no missing values." : null,
    ]
      .filter(Boolean)
      .join(" "),
  };
}

const FIT_ON: ApiItem = {
  name: "fit_on",
  kind: "option",
  type: '"all"',
  required: false,
  default: '"all"',
  summary: "The rows the step learns from: called directly on a dataset, every row",
  detail: "To learn on the training part only (so nothing leaks into the evaluation), put the step in a `DataScript` with a split: see [DataScript](" + nodeDocHref("data/DataScript") + ").",
};

function opNode(c: ApiCategory, op: ApiOp, group?: string): DocNode {
  const spec = getOperation(op.id);
  const byEngine = new Map(spec.params.map((p) => [p.name, p]));
  const T = `${op.fn[0]!.toUpperCase()}${op.fn.slice(1)}Options`;
  const optionItems = op.options.map((o) => (o.engine === null ? (o.name === "columns" ? columnsItem(op) : FIT_ON) : specItem(o, byEngine.get(o.engine))));
  return leaf(
    op.fn,
    op.fn,
    `${spec.label}: ${spec.doc.summary}`,
    () => ({
      kind: "function",
      importCode: opImport(c, op.fn),
      intro: [
        `**${spec.label}**: ${spec.doc.summary}`,
        spec.doc.formula ? `Formula: \`${spec.doc.formula}\`.` : "",
        spec.doc.reference ? `Matches \`${spec.doc.reference}\`.` : "",
        spec.doc.notes ?? "",
        spec.kind === "fitted"
          ? "The step learns from the data (a mean, a category list…). Called directly on a dataset it learns from every row: fine to explore, not to evaluate a model. In a `DataScript` that splits the data, it learns from the training part only."
          : spec.kind === "split"
            ? "The step splits the rows: it returns the parts, not one dataset."
            : "",
        `The same step in the No-Code version: [${spec.label}](${docHref("preprocess", op.id)}).`,
      ]
        .filter(Boolean)
        .join("\n\n"),
      signature: `function ${op.fn}(data: Dataset, options?: ${T}): Promise<${op.returns}>;`,
      params: [
        req("data", "Dataset", "The dataset the step reads (it is not changed)"),
        opt("options", T, "{}", optionItems.length ? "The step's settings (omitted: the No-Code defaults)" : "No settings: the step has none", optionItems.length ? { children: optionItems } : {}),
      ],
      returns:
        op.returns === "SplitDatasets"
          ? returns("Promise<SplitDatasets>", "The parts of the split", { children: [field("train", "Dataset", "The training part"), field("validation", "Dataset | undefined", "The validation part, when the split makes one"), field("test", "Dataset | undefined", "The test part, when the split makes one")] })
          : returns("Promise<Dataset>", "A new version of the dataset (a new handle; `data` is kept as it was)"),
      example: opExample(c, op),
    }),
    group,
  );
}

const CATEGORY_LABEL: Record<string, string> = {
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
        c.id,
        c.id,
        `${CATEGORY_LABEL[c.id] ?? c.id}: ${c.ops.length} functions`,
        () => ({
          kind: "overview",
          importCode: `import * as ${c.namespace} from "spinoml/preprocessing/${c.id}";`,
          intro: [
            `\`spinoml/preprocessing/${c.id}\` holds the **${CATEGORY_LABEL[c.id] ?? c.id}** steps of the No-Code Script Builder, one function each. Every function takes a \`Dataset\` and its options, and returns a new version of the dataset${c.ops.some((o) => o.returns === "SplitDatasets") ? " (the split functions return its parts)" : ""}.`,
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
  decomposition: "Dimensionality reduction",
};

const EXAMPLE_TARGET: Record<string, string> = { classification: '"churned"', regression: '"income"' };

function modelExampleParams(m: ApiModel): string {
  const spec = getAlgorithm(m.id);
  const byEngine = new Map(spec.params.map((p) => [p.name, p]));
  const entries: string[] = [];
  for (const o of m.params) {
    const p = o.engine ? byEngine.get(o.engine) : undefined;
    if (!p || p.dependsOn || p.default === undefined || p.reportOnly) continue;
    if (typeof p.default === "object" && p.default !== null) continue;
    entries.push(`${o.name}: ${show(p.default)}`);
    if (entries.length === 2) break;
  }
  return entries.length ? `{ ${entries.join(", ")} }` : "";
}

/** The model classes: Overview and Instantiate each; their shared methods are `Model`'s. */
export function modelClassNodes(): DocNode[] {
  const order = Object.keys(FAMILY_LABEL);
  const byFamily = [...API.models].sort((a, b) => order.indexOf(a.family) - order.indexOf(b.family));
  return byFamily.map((m) => {
    const spec = getAlgorithm(m.id);
    const sup = spec.supports;
    const target = EXAMPLE_TARGET[m.family] ?? "null";
    const params = modelExampleParams(m);
    const supported = [sup.sampleWeight ? "sample weights" : null, sup.classWeight ? "class weights" : null, sup.proba === true ? "probabilities" : sup.proba === "option" ? "probabilities (an option)" : null, sup.decision ? "decision values" : null, sup.predictsNewData ? "predictions on new data" : null].filter(Boolean);
    const byEngine = new Map(spec.params.map((p) => [p.name, p]));
    const paramItems = m.params.map((o) => specItem(o, o.engine ? byEngine.get(o.engine) : undefined, "parameter"));
    const shared = nodeDocHref("models/Model");
    return section(
      m.cls,
      m.cls,
      `${spec.label}${m.baseline ? " (baseline)" : ""}`,
      () => ({
        kind: "overview",
        importCode: `import { ${m.cls} } from "spinoml/models";`,
        intro: [
          `**${m.cls}** is ${spec.label} (\`${m.id}\`): ${spec.doc.summary}`,
          spec.doc.reference ? `Matches \`${spec.doc.reference}\`.` : "",
          spec.doc.notes ?? "",
          `Task: ${FAMILY_LABEL[m.family] ?? m.family}.${supported.length ? ` Supports ${supported.join(", ")}.` : ""}`,
          `Create one with its parameters (see Instantiate), then use the methods every model shares, documented once in [Model](${shared}): **train**, **search**, **preflight** and **saveConfig**. Training returns a \`TrainingRun\`; awaiting it gives a \`TrainingResult\`, whose **model** is a \`TrainedModel\` that predicts and saves.`,
          `The same model in the No-Code version: [${spec.label}](${docHref("models", m.id)}).`,
        ]
          .filter(Boolean)
          .join("\n\n"),
        example:
          m.family === "classification" || m.family === "regression"
            ? [`import { ${m.cls} } from "spinoml/models";`, `import { Dataset } from "spinoml/data";`, "", `const training_dataset = await Dataset.load("customers.csv");`, `const model = new ${m.cls}(${params});`, `const result = await model.train(${target}, training_dataset);`, `console.log(result.summary);`, `const new_customers = await Dataset.load("new_customers.csv");`, `const predictions = await result.model.predict(new_customers);`, `console.log(predictions.predictions);`].join("\n")
            : [`import { ${m.cls} } from "spinoml/models";`, `import { Dataset } from "spinoml/data";`, "", `const training_dataset = await Dataset.load("customers.csv");`, `const model = new ${m.cls}(${params});`, `const result = await model.train(null, training_dataset);`, `console.log(result.summary);`, `await result.model.save("${m.id}.json");`].join("\n"),
      }),
      [
        leaf("instantiate", "Instantiate", `Create a ${m.cls} with its parameters`, () => ({
          kind: "instantiate",
          importCode: `import { ${m.cls} } from "spinoml/models";`,
          intro: `\`new ${m.cls}(params)\` creates the model, not trained yet. Every parameter is optional: an omitted one takes the No-Code default. Unknown names, wrong types and out-of-range values throw an \`OptionError\` at once.`,
          signature: `new ${m.cls}(params?: ${m.cls}Params);`,
          params: [opt("params", `${m.cls}Params`, "{}", `The model's ${m.params.length} parameter(s)`, paramItems.length ? { children: paramItems } : {})],
          properties: [
            { name: "algorithm_id", kind: "property", type: "string", summary: `The algorithm's id: \`"${m.id}"\`` },
            { name: "label", kind: "property", type: "string", summary: `Its name: "${spec.label}"` },
            { name: "params", kind: "property", type: "Readonly<Record<string, unknown>>", summary: "Every parameter in force, the defaults filled in" },
            { name: "pausable", kind: "property", type: "boolean", summary: "Whether its training can pause (the MLP trained in epochs)" },
            ...(["train", "search", "preflight", "saveConfig"] as const).map((n): ApiItem => ({ name: n, kind: "method", summary: `Shared by every model: see Model › ${n}`, href: nodeDocHref(`models/Model/${n}`) })),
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

/** Every chart kind `Chart.create` draws, with its options (as `listChartKinds()` lists them). */
export function chartKindItems(): ApiItem[] {
  const ds = new Set(kindsForSource("dataset").map((s) => s.kind));
  const run = new Set(kindsForSource("run").map((s) => s.kind));
  const out = new Set(kindsForSource("outputs").map((s) => s.kind));
  return listCharts()
    .filter((s) => ds.has(s.kind) || run.has(s.kind))
    .map((s) => {
      const sources = [ds.has(s.kind) ? "a dataset" : null, run.has(s.kind) ? "a training result" : null, out.has(s.kind) ? "prediction outputs" : null].filter(Boolean);
      const col = s.inputs.columns;
      const options = s.options.map((p) => specItem({ name: snakeOf(p.name), engine: p.name, ts: chartTs(p) }, p));
      const children: ApiItem[] = [
        field("sources", "string", `Drawn from ${sources.join(", ")}`),
        field("columns", "Array<string | number>", col ? `${col.min === col.max ? col.min : `${col.min} to ${col.max}`} column(s)${col.numeric ? ", numeric" : ""}` : "Takes no columns"),
        ...(s.inputs.groupBy ? [field("group_by", "string | null", "Accepts a column to group by")] : []),
        ...(s.refits ? [field("refits", "true", "Refits the model (slow): from a training result only")] : []),
        ...options,
      ];
      return { name: s.kind, kind: "chart kind" as const, type: "string", summary: `${s.label}: ${s.doc}`.replace(/\.$/, ""), children, detail: `${s.label}. ${options.length ? "Its options go in `request.options`." : "It has no options."} The same chart in the No-Code version: [${s.label}](${docHref("visualize", s.kind)}).` };
    });
}

export { containsText };
