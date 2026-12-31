/**
 * The Documentation for AI coding tools: `llms.txt`, the entry point, and the files of `llms/`. The
 * entry point holds the rules, a complete example, and what each file is for, so that an AI reads
 * everything a task needs and little else: the models that fit its task, then the one it chooses, whole.
 * `scripts/package-gen.mjs` writes them in the npm package; the website serves the same files.
 */
import { docText } from "../content";
import { listMetrics } from "../../../src/metrics/registry";
import "../../../src/metrics/specs";
import { getOperation } from "../../../src/pipeline/registry";
import { CAPACITY } from "../../../src/validation/capacity-data";
import { defaultText, walk, type ApiItem, type ApiPage, type DocNode } from "./model";
import { API, CATEGORY_LABEL, FAMILY_LABEL } from "./generated";
import { CHART_CATEGORIES, CHART_TEXTS } from "./charts-text";
import { WHEN } from "./model-texts";
import { sklearnClass, sklearnName } from "./sklearn";
import { TYPES } from "./types";
import { docsTree } from "./tree";

const SITE = "https://spinoml.com/";
const camel = (id: string) => id.replace(/_([a-z0-9])/g, (_m, x: string) => x.toUpperCase());

// ── The files, and the pages each one holds, in the order they are written ────

interface LlmsFile {
  path: string;
  title: string;
  /** What to find in it: the entry point's line. */
  about: string;
  /** The pages it holds: a path of the Documentation, with everything under it. */
  pages: string[];
}

const OPS_FILE = (id: string) => `llms/preprocessing/${camel(id)}.md`;
const FILES: LlmsFile[] = [
  { path: "llms/get-started.md", title: "Get Started", about: "A complete first project, step by step; installation, modules, optional packages", pages: ["start", "install"] },
  { path: "llms/data/reading.md", title: "Reading data", about: "Read a CSV file, an upload, a text or rows in memory: `Dataset.load`, `fromBuffer`, `fromText`, `fromRows`, and every reading option (separator, types, dates, missing values, roles)", pages: ["data/files", "data/Dataset/load", "data/Dataset/loadMany", "data/Dataset/loadZip", "data/Dataset/fromText", "data/Dataset/fromBuffer", "data/Dataset/fromRows", "data/Dataset/tutorial"] },
  { path: "llms/data/dataset.md", title: "Dataset", about: "Everything a `Dataset` holds and does: columns, roles, target, profile, correlations, rows, writing a CSV", pages: ["data/Dataset"] },
  { path: "llms/preprocessing.md", title: "Preprocessing: choose the operations", about: "Every operation in one line, how to call them, and how to choose columns", pages: ["preprocessing"] },
  { path: "llms/data/scripts.md", title: "Preparation scripts", about: "`DataScript`: prepare the data for a model without leaks, split, combine several datasets, save and reuse a script", pages: ["data/preparation", "data/DataScript", "data/Data"] },
  { path: "llms/data/fix-data.md", title: "fixData", about: "Repair a messy file: titles, uneven rows, mixed numbers, units, dates and booleans", pages: ["data/fixData"] },
  { path: "llms/data/functions.md", title: "Describe and print data", about: "`describeDataset`, `printDataset`, `printProfile`, `saveProfile`, `listOperations`, `describeOperation`", pages: ["data"] },
  ...API.categories.map((c): LlmsFile => ({ path: OPS_FILE(c.id), title: `Preprocessing: ${CATEGORY_LABEL[c.id]!}`, about: c.ops.map((o) => `\`${o.id}\``).join(", "), pages: [c.subpath ? `preprocessing/${camel(c.id)}` : `preprocessing/${c.ops[0]!.fn}`] })),
  { path: "llms/models/train.md", title: "Train and measure", about: "`model.train` and all its options, and every way to measure a model: needed for every training", pages: ["models/evaluation", "models/Model/train"] },
  { path: "llms/models/search.md", title: "Search the best settings", about: "`model.search`: a grid or random draws, the ranges, the metric, the result", pages: ["models/Model/search"] },
  { path: "llms/models/model.md", title: "Model", about: "What every model class shares, besides training: check a training before running it (`preflight`), save the settings, load a trained model (`Model.load`, `Model.fromJSON`), list the algorithms", pages: ["models/Model"] },
  { path: "llms/models/result.md", title: "TrainingResult", about: "What a training gives: metrics, predictions, warnings, reports and files", pages: ["models/TrainingResult"] },
  { path: "llms/models/run.md", title: "TrainingRun and SearchRun", about: "Follow the progress of a training or a search, pause, resume, cancel", pages: ["models/TrainingRun", "models/SearchRun"] },
  { path: "llms/models/predict.md", title: "Predict", about: "`TrainedModel`: predict new rows, probabilities, unusual rows, the columns a row must hold, save and load a model", pages: ["models/predictions", "models/TrainedModel"] },
  { path: "llms/models/compare.md", title: "Several models", about: "Predict the same rows with several models, and compare them: `predictMany`, `compareModels`, `PredictionRun`", pages: ["models/predictMany", "models/compareModels", "models/PredictionRun"] },
  { path: "llms/models/metrics.md", title: "Metrics", about: "Every metric: its id, formula, range and better direction", pages: ["models/metrics", "models/listMetrics"] },
  { path: "llms/models/describe.md", title: "Models as data", about: "Build a settings form or choose a model at run time: `describeModel`, `MODEL_CLASSES`", pages: ["models"] },
  ...API.models.map((m): LlmsFile => ({ path: `llms/models/${m.cls}.md`, title: m.cls, about: WHEN[m.id]!, pages: [`models/${m.cls}`] })),
  { path: "llms/charts.md", title: "Charts", about: "`Chart.create`, `save`, `toSvg`, `toJSON`: how every chart is drawn, saved and shown in a page", pages: ["charts/Chart", "charts/listChartKinds", "charts"] },
  ...CHART_CATEGORIES.map((c): LlmsFile => ({ path: `llms/charts/${c.id}.md`, title: `Charts: ${c.title}`, about: Object.entries(CHART_TEXTS).filter(([, x]) => x.category === c.id).map(([kind, x]) => `\`${kind}\` (${x.title})`).join(", "), pages: [`charts/${c.id}`] })),
  ...docsTree().find((n) => n.id === "integrate")!.children!.map((n): LlmsFile => ({ path: `llms/integrate/${n.id}.md`, title: n.title, about: n.summary, pages: [`integrate/${n.id}`] })),
  { path: "llms/integrate/overview.md", title: "SpinoML in an application", about: "What runs where, and the usual path", pages: ["integrate"] },
  { path: "llms/runtime.md", title: "The runtime", about: "`SpinoML.configure`, `ready`, `close`: the worker threads and the versions", pages: ["spinoml/SpinoML"] },
  { path: "llms/errors.md", title: "Errors", about: "Every error, its `code` and its `details`", pages: ["spinoml/errors"] },
  { path: "llms/types.md", title: "Types", about: "Every TypeScript type of the package, and the file that explains it", pages: ["spinoml/types", "spinoml"] },
  { path: "llms/scikit-learn.md", title: "For scikit-learn users", about: "scikit-learn's names, and SpinoML's", pages: ["scikit-learn"] },
  { path: "llms/info.md", title: "Useful information", about: "Privacy, capacity (time and memory by number of rows), reproducibility, file formats, licence", pages: ["info"] },
  { path: "llms/accuracy.md", title: "Proof of scientific accuracy", about: "How the numbers are tested against the reference libraries", pages: ["accuracy"] },
];

/** The file that holds a page: the most precise one. */
const fileOf = (page: string): string | null => {
  let best: { path: string; size: number } | null = null;
  for (const f of FILES) for (const p of f.pages) if ((page === p || page.startsWith(`${p}/`)) && p.length > (best?.size ?? -1)) best = { path: f.path, size: p.length };
  return best?.path ?? null;
};

// ── Texts ─────────────────────────────────────────────────────────────────

const metricsList = () => listMetrics().map((m) => `- \`${m.id}\` (${m.label}): ${m.direction === "none" ? "neither direction is better" : `${m.direction} is better`}; range ${m.doc.range}; \`${m.doc.formula}\`; as ${m.doc.reference}.${m.doc.note ? ` ${m.doc.note}` : ""}`).join("\n");
const capacityList = () =>
  [["Models", CAPACITY.algorithm], ["Operations", CAPACITY.operation]]
    .map(([title, entries]) => `${title as string}, for the largest number of rows measured (8 columns):\n${Object.values(entries as typeof CAPACITY.algorithm).filter((e) => e.points.length).map((e) => {
      const p = e.points[e.points.length - 1]!;
      return `- ${e.label}: ${p.rows} rows, ${p.ms < 1000 ? `${p.ms.toFixed(0)} ms` : `${(p.ms / 1000).toFixed(1)} s`}, ${(p.engineBytes / 1048576).toFixed(0)} MiB${e.fit ? `, time grows as rows^${e.fit.timeExponent.toFixed(2)}` : ""}`;
    }).join("\n")}`)
    .join("\n\n");
const sklearnModels = () => API.models.flatMap((m) => {
  const cls = sklearnClass(m.id);
  if (!cls) return [];
  const other = m.params.flatMap((p) => {
    const name = sklearnName(m.id, p.name);
    const same = `\`${p.name.replace(/(?!^)[A-Z]/g, (c) => `_${c.toLowerCase()}`)}\``;
    return name === same || (p.name === "C" && name === "`C`") ? [] : [`${p.name}: ${name ?? "not in scikit-learn"}`];
  });
  return [`- \`${m.cls}\`: \`${cls}\`${other.length ? ` (${other.join("; ")})` : ""}`];
}).join("\n");
const sklearnFunctions = () => API.categories.flatMap((c) => c.ops).filter((o) => /sklearn/.test(getOperation(o.id).doc.reference ?? "")).map((o) => `- \`${o.fn}\` (\`${o.id}\`): \`${getOperation(o.id).doc.reference}\``).join("\n");
const TABLES: Record<string, () => string> = { metrics: metricsList, capacity: capacityList, "sklearn-models": sklearnModels, "sklearn-functions": sklearnFunctions, accuracy: () => `The table of every item is on ${SITE}#/docs/accuracy.` };

/** A page's text: its links lead to the files, its headings are under the page's own. */
function prose(text: string, level = 2): string {
  return text
    .split(/(```[\s\S]*?```)/)
    .map((part, i) =>
      i % 2
        ? part
        : part
            .replace(/\]\(#\/docs\/?([^)#]*)(?:#[^)]*)?\)/g, (_m, page: string) => `](${fileOf(page) ?? "llms.txt"})`)
            .replace(/\]\(#\//g, `](${SITE}#/`)
            .replace(/ \{#[\w-]+\}$/gm, "")
            .replace(/^\{\{(.*)\}\}$/gm, (_m, name: string) => TABLES[name]!())
            .replace(/^(#{2,4}) /gm, (_m, h: string) => `${"#".repeat(Math.min(6, h.length - 2 + level + 1))} `),
    )
    .join("")
    .trim();
}
const line = (text: string) => prose(text).replace(/\s*\n\s*-\s+/g, " • ").replace(/\s+/g, " ");

/** Where a list of fields was written first: the other places lead to it instead of repeating it. */
type Written = Map<string, { file: string; where: string }>;
const groupKey = (items: readonly ApiItem[]) => items.map((i) => `${i.name}:${i.summary}:${(i.values ?? []).map((v) => v.value).join()}`).join("|");

class Writer {
  constructor(
    private readonly file: string,
    private readonly written: Written,
  ) {}

  item(i: ApiItem, depth: number, where: string): string[] {
    const bits = [i.type ? `\`${i.type}\`` : null, i.required === undefined ? null : i.required ? "required" : i.default !== undefined ? `optional, default ${defaultText(i.default)}` : "optional"].filter(Boolean);
    const pad = "  ".repeat(depth);
    const name = i.signature ? `\`${i.signature}\`` : `**${i.name}**`;
    const href = i.href ? fileOf(i.href.replace("#/docs/", "")) : null;
    const text = `${line(i.summary)}.${i.detail ? ` ${line(i.detail)}` : ""}${href && href !== this.file ? ` See ${href}.` : ""}`;
    const out = [`${pad}- ${name}${bits.length ? ` (${bits.join("; ")})` : ""}: ${text}`];
    if (i.values?.length) out.push(...this.group(i.values.map((v) => v.value).join("|"), i.values.length > 6, `${where} › ${i.name}`, pad, "values", () => i.values!.map((v) => `${pad}  - \`${v.value}\`: ${line(v.doc)}.`)));
    if (i.children?.length) out.push(...this.group(groupKey(i.children), i.children.length > 3, `${where} › ${i.name}`, pad, i.children.every((c) => c.kind === "event") ? "events" : "fields", () => i.children!.flatMap((c) => this.item(c, depth + 1, `${where} › ${i.name}`))));
    return out;
  }

  /** The lines of a list, or where to find them when they are already written (the long ones only). */
  private group(key: string, long: boolean, where: string, pad: string, what: string, lines: () => string[]): string[] {
    const at = this.written.get(key);
    if (long && at && (what !== "values" || at.file === this.file)) return [`${pad}  - (Its ${what}: ${at.file === this.file ? "above" : `in ${at.file}`}, under ${at.where}.)`];
    if (long) this.written.set(key, { file: this.file, where });
    return lines();
  }

  list(title: string, items: readonly ApiItem[] | undefined, where: string): string[] {
    return items?.length ? [`${title}:\n${items.flatMap((i) => this.item(i, 0, where)).join("\n")}`] : [];
  }

  /** A page of code, whole. */
  page(node: DocNode, path: string[]): string {
    const p: ApiPage = node.page();
    const cls = path.length > 2 && !node.children ? path[path.length - 2] : null;
    const title = cls && !["errors", "types"].includes(cls) && path[0] !== "charts" ? `${cls} › ${node.title}` : path[0] === "charts" && cls === "Chart" ? `Chart › ${node.title}` : node.title;
    if (p.kind === "page") return `## ${node.title}\n\n${prose(docText(p.file!))}`;
    return [
      `## ${title}`,
      ...(p.example?.includes(p.importCode) ? [] : [`\`\`\`ts\n${p.importCode}\n\`\`\``]),
      prose(p.intro),
      ...(p.signature ? [`Signature:\n\`\`\`ts\n${p.signature}\n\`\`\``] : []),
      ...this.list("Parameters", p.params, title),
      ...(p.returns ? this.list("Returns", [{ ...p.returns, name: "result" }], title) : []),
      ...this.list("Properties and methods", p.properties, title),
      ...(p.blocks ?? []).map((b) => [`### ${b.title}`, ...(b.intro ? [prose(b.intro)] : []), ...(b.items.length ? [b.items.flatMap((i) => this.item(i, 0, `${title} › ${b.title}`)).join("\n")] : [])].join("\n\n")),
      ...(p.example ? [`Example:\n\`\`\`ts\n${p.example}\n\`\`\``] : []),
    ].join("\n\n");
  }
}

// ── The files that aren't a plain list of pages ───────────────────────────

const operationsList = () =>
  API.categories.map((c) => `### ${CATEGORY_LABEL[c.id]!} (${OPS_FILE(c.id)})\n\n${c.ops.map((o) => `- \`${o.id}\` (function \`${o.fn}\`): ${getOperation(o.id).doc.summary.split(/(?<=[.]) (?=[A-Z])/)[0]!}`).join("\n")}`).join("\n\n");

const typesList = () =>
  Object.entries(TYPES)
    .map(([name, t]) => {
      const file = TYPE_HOME[name] ?? HOME_OF_GROUP[t.group]!;
      return `- \`${name}\`: ${t.summary}. In ${file}${t.values && t.values.length <= 9 ? `. Values: ${t.values.map((v) => `\`${v.value}\``).join(", ")}` : ""}.`;
    })
    .join("\n");
const HOME_OF_GROUP: Record<string, string> = { Runtime: "llms/runtime.md", Data: "llms/data/reading.md", Scripts: "llms/data/scripts.md", fixData: "llms/data/fix-data.md", Training: "llms/models/train.md", Predictions: "llms/models/predict.md", Charts: "llms/charts.md" };
const TYPE_HOME: Record<string, string> = Object.fromEntries(
  Object.entries({
    "llms/data/dataset.md": ["DatasetColumn", "DatasetVersion", "CellValue", "RowSelection", "CsvOptions", "SchemaDiffResult", "DatasetProfile", "ProfileSummaryRow", "CorrelationResult"],
    "llms/data/functions.md": ["PrintDatasetOptions", "PrintProfileOptions", "DatasetDescription", "ParameterInfo", "OperationSummary", "OperationInfo"],
    "llms/preprocessing.md": ["ColumnSelectorInput", "ColumnRule", "TypeGroup"],
    "llms/models/run.md": ["TrainingProgress", "TrainingCheckpointInfo", "TrainingEvents", "RunState"],
    "llms/models/result.md": ["MetricSummary", "EvalSetView", "TrainingOutputSet", "TrainingResultJson", "TrainingFilesInput", "TrainingFiles", "UploadedOutputSet"],
    "llms/models/describe.md": ["ModelInfo"],
    "llms/models/metrics.md": ["MetricInfo", "MetricTask"],
    "llms/models/compare.md": ["ModelComparison", "PredictionPair", "RankingView", "PredictionRunFile"],
  }).flatMap(([file, names]) => names.map((n) => [n, file])),
);

/** A model's file: its class, whole, without what every model shares. */
const MODEL_NOTE = "The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.";
const OPS_NOTE = `Each operation is a step of a script, \`script.add("<id>", { columns, …settings })\`, given to a training (llms/data/scripts.md), or a function called on a dataset, \`await fn(dataset, { columns, …settings })\`. The settings are the same.`;

function operation(node: DocNode, writer: Writer): string {
  const p = node.page();
  const id = /operation `(\w+)`/.exec(p.intro)![1]!;
  const intro = p.intro.split("\n\n").filter((x) => !/^In a \[DataScript\]/.test(x)).join("\n\n");
  const options = p.params!.find((x) => x.name === "options")!.children ?? [];
  const items = options.filter((i) => i.name !== "fitOn").map((i) => (i.name === "columns" ? { ...i, children: undefined as never, detail: `${(i.detail ?? "").split(" Give a list")[0]} A list of names, or a choice by rules: see llms/preprocessing.md.` } : i));
  return [`## ${id} (function ${node.title})`, prose(intro), items.length ? `Settings:\n${items.flatMap((i) => writer.item(i, 0, id)).join("\n")}` : "No settings.", ...(/SplitDatasets/.test(p.returns!.type ?? "") ? writer.list("Returns the parts", p.returns!.children, id) : []), ...(p.blocks ?? []).map((b) => `### ${b.title}\n\n${prose(b.intro ?? "")}`), `Example:\n\`\`\`ts\n${p.example!}\n\`\`\``].join("\n\n");
}

const SELECTOR_ITEM = () => {
  const page = walk(docsTree()).find((x) => x.path.join("/") === "data/DataScript/add")!.node.page();
  return page.params![1]!.children!.find((c) => c.name === "columns")!;
};

/** Every file, by its path in the package and on the website. */
export function llmsFiles(): Record<string, string> {
  const nodes = walk(docsTree());
  const written: Written = new Map();
  const out: Record<string, string> = {};
  for (const f of FILES) {
    const writer = new Writer(f.path, written);
    const parts = [`# ${f.title}`, f.path.startsWith("llms/preprocessing/") ? OPS_NOTE : `Part of the Documentation of SpinoML; llms.txt says what the other files hold.`];
    const mine = f.pages.flatMap((page) => nodes.filter(({ path }) => (path.join("/") === page || path.join("/").startsWith(`${page}/`)) && fileOf(path.join("/")) === f.path && (f.pages.includes(path.join("/")) || f.pages.find((p) => path.join("/").startsWith(`${p}/`)) === page)));
    const done = new Set<string>();
    for (const { node, path } of mine) {
      const key = path.join("/");
      if (done.has(key)) continue;
      done.add(key);
      if (f.path === "llms/types.md") {
        if (path.length === 1) parts.push(prose(node.page().intro));
        continue;
      }
      if (path[0] === "preprocessing" && path.length > 1) {
        if (!node.children) parts.push(operation(node, writer));
        continue;
      }
      if (key === "preprocessing") {
        parts.push(prose(node.page().intro), "## Choosing the columns", writer.item(SELECTOR_ITEM(), 0, "Choosing the columns").join("\n"), "## Every operation", operationsList());
        continue;
      }
      // A page whose only content is the list of the pages under it says nothing more here.
      if (node.children && ["data", "models", "charts"].includes(key)) {
        if (key === "charts") parts.push(`## Every chart\n\n${CHART_CATEGORIES.map((c) => `- ${c.title} (llms/charts/${c.id}.md): ${Object.entries(CHART_TEXTS).filter(([, x]) => x.category === c.id).map(([kind, x]) => `\`${kind}\`: ${x.shows.charAt(0).toLowerCase()}${x.shows.slice(1)}`).join("; ")}`).join("\n")}`);
        continue;
      }
      if (key === "spinoml/errors") {
        parts.push(prose(node.page().intro), "Every error has **code** (`string`), **message** (`string`), **details** (an object: its fields are below) and **cause** (the original error, when there is one).", `\`\`\`ts\n${node.page().example!}\n\`\`\``);
        continue;
      }
      if (key.startsWith("spinoml/errors/") && node.id !== "isCancellation") {
        const p = node.page();
        const [code, details, ...rest] = ["code", "details", "report"].map((n) => p.properties!.find((x) => x.name === n));
        if (node.id !== "SpinoMLError") parts.push([`## ${node.title}`, `${p.intro.replace(/^`?\w+`? is thrown when: /, "Thrown when: ").replace(/ It extends `SpinoMLError`\..*$/, "").replace(/, which extends `SpinoMLError`/, "").replace(/ You do not create it.*$/, "")} Its **code** is ${/`[^`]+`/.exec(code!.summary)?.[0] ?? "that of the class below it"}.`, ...[details, ...rest].flatMap((x) => (x?.children ? [`**${x.name}**:\n${x.children.flatMap((i) => writer.item(i, 0, node.title)).join("\n")}`] : []))].join("\n\n"));
        continue;
      }
      if (key.startsWith("charts/") && node.children && path[1] !== "Chart") {
        parts.push(prose(node.page().intro));
        continue;
      }
      if (path[0] === "models" && API.models.some((m) => m.cls === path[1])) {
        const p = node.page();
        if (node.children) parts.push(prose(p.intro.split("\n\n").filter((x) => !/^Create one with/.test(x)).join("\n\n")), MODEL_NOTE, ...(p.blocks ?? []).map((b) => [`## ${b.title}`, prose(b.intro ?? ""), ...(b.items.length ? [b.items.flatMap((i) => writer.item(i, 0, b.title)).join("\n")] : [])].join("\n\n")), `## Example\n\n\`\`\`ts\n${p.example!}\n\`\`\``);
        else parts.splice(4, 0, `## Parameters\n\n\`${p.signature!}\`. ${prose(p.intro).split(". ").slice(1).join(". ")}\n\n${(p.params![0]!.children ?? []).flatMap((i) => writer.item(i, 0, "Parameters")).join("\n") || "None."}`);
        continue;
      }
      parts.push(writer.page(node, path));
    }
    if (f.path === "llms/types.md") parts.push(typesList());
    // A link to the file it is in leads nowhere.
    out[f.path] = `${parts.join("\n\n").replace(/\[([^\]]+)\]\(([^)]+)\)/g, (all, label: string, to: string) => (to === f.path ? `${label} (in this file)` : all))}\n`;
  }
  return { "llms.txt": entry(out), ...out };
}

// ── The entry point ───────────────────────────────────────────────────────

const START = `import { Chart, DataScript, Dataset, Model, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
console.log(dataset.columns, dataset.warnings);

const script = new DataScript("Prepare")
  .add("impute_simple", { columns: ["income"], strategy: "median" })
  .add("one_hot", { columns: ["city"], handleUnknown: "ignore" });

const model = new RandomForestClassifier({ nEstimators: 200 });
const result = await model.train("churned", dataset, { script, features: { include: ["age", "income", "city"] }, seed: 42 });
console.log(result.summary.test, result.warnings);
await result.model.save("model.json");

const trainedModel = await Model.load("model.json");
const output = await trainedModel.predict([{ age: 42, income: 38000, city: "Paris" }]);
console.log(output.predictions, output.classLabels, output.proba);

const chart = await Chart.create("confusion", { result });
await chart.save("confusion.svg");`;

function entry(files: Record<string, string>): string {
  const tokens = (path: string) => `~${Math.max(1, Math.round(files[path]!.length / 4000))}k tokens`;
  const row = (path: string) => {
    const f = FILES.find((x) => x.path === path)!;
    return `- ${path} (${tokens(path)}): ${f.about.replace(/\.$/, "")}.`;
  };
  const of = (prefix: string) => FILES.filter((f) => f.path.startsWith(prefix)).map((f) => row(f.path));
  const models = (family: string) => API.models.filter((m) => m.family === family || (m.id === "mlp" && ["regression", "classification"].includes(family))).map((m) => `- \`${m.cls}\` (llms/models/${m.cls}.md, ${tokens(`llms/models/${m.cls}.md`)}): ${WHEN[m.id]!}`);
  return `${[
    "# SpinoML",
    "> SpinoML is an npm package for Node.js: data preprocessing, model training and inference, and visualization. It runs in your process, makes no network request, and its results are tested against scikit-learn, SciPy, statsmodels, NumPy, pandas and PyTorch.",
    "This file is the entry point of the Documentation, for AI coding tools. Read it whole. It says which files to read for your task: each one is complete on its subject, so read those that your task needs, whole, and no others.",
    `The paths below start from the folder of this file: \`node_modules/spinoml/\` in a project where the package is installed, or ${SITE} on the web (for example ${SITE}llms/models/train.md).`,
    "## Rules",
    [
      "- It runs on the server (Node.js 22.12 or later), never in a web page.",
      "- Every name is in camelCase, and every computation returns a promise: use `await`.",
      "- Everything is imported from `spinoml`, except the preprocessing functions, from `spinoml/preprocessing`. Some examples import from `spinoml/data`, `spinoml/models` or `spinoml/charts`: it is the same.",
      "- Models read numbers, without missing values: prepare the data with a `DataScript`, given to `train` as `script`. Its steps then learn from the training rows only, and nothing leaks into the scores. Do not prepare the data yourself before `train`.",
      "- To join or stack datasets, use a script that does only that, and train on the dataset it makes: the model keeps the steps that come after a join, not the join.",
      "- Give new rows to `predict` as they are: never prepared, and never through the script again. The model keeps its preparation, with the values it learned, and applies it. Rows that look already prepared are refused. Give the names of the columns and the units of the training data exactly.",
      "- `train` already splits the data and measures the model: read `result.summary.test`. There is no separate `fit` or `score`.",
      "- A column of `yes` and `no` is read as true and false: a model trained on it predicts `true` and `false`.",
      "- A PNG chart needs the package `@resvg/resvg-js`, and a PDF needs it and `jpeg-js`: install them with npm. SVG and HTML need nothing.",
      "- A column with the role `id` is left out by itself. A postal code or a code written as a number is a category: give its type when you read the file.",
      "- An unknown option, a wrong value or an option without effect throws an `OptionError`, whose message says what to write: read it, and never guess a name.",
      "- Read `dataset.warnings`, `result.warnings` and the `warnings` of each prediction.",
    ].join("\n"),
    "## A complete example",
    `\`\`\`ts\n${START}\n\`\`\``,
    "## Which files to read",
    [
      "- Read a file or rows: llms/data/reading.md. When the file is messy (titles, mixed dates or units): llms/data/fix-data.md.",
      "- Prepare the data: llms/preprocessing.md to choose the operations, then the file of each category you use, and llms/data/scripts.md.",
      "- Train and measure a model: choose the model below and read its file, then llms/models/train.md and llms/models/result.md.",
      "- Search the best settings, or the number of groups of a clustering: the file of the model, then llms/models/search.md and llms/models/train.md.",
      "- Forecast from past values: llms/data/scripts.md, llms/preprocessing/dates.md and llms/models/train.md.",
      "- Use a trained model: llms/models/predict.md. In an application, also the page of llms/integrate/ that fits.",
      "- Draw a chart: llms/charts.md, then the file of the chart's category.",
    ].join("\n"),
    "## Models",
    ...["classification", "regression", "clustering", "anomaly"].map((f) => {
      const head: Record<string, string> = {
        classification: "To predict a class (yes / no, a category)",
        regression: "To predict a quantity (a price, a duration)",
        clustering: "To make groups of similar rows, without a target",
        anomaly: "To find unusual rows, without a target",
      };
      return `### ${FAMILY_LABEL[f]!}. ${head[f]}\n\n${models(f).join("\n")}`;
    }),
    "## Preparing data, by category",
    of("llms/preprocessing").join("\n"),
    "## Charts, by category",
    [row("llms/charts.md"), ...of("llms/charts/")].join("\n"),
    "## Data",
    of("llms/data/").join("\n"),
    "## Training and predictions",
    ["train", "search", "result", "model", "run", "predict", "compare", "metrics", "describe"].map((n) => row(`llms/models/${n}.md`)).join("\n"),
    "## In an application",
    of("llms/integrate/").join("\n"),
    "## The rest",
    ["get-started", "runtime", "errors", "types", "scikit-learn", "info", "accuracy"].map((n) => row(`llms/${n}.md`)).join("\n"),
  ].join("\n\n")}\n`;
}

/** The pages of the Documentation that no file holds (a test wants none). */
export const pagesWithoutFile = (): string[] => walk(docsTree()).map((x) => x.path.join("/")).filter((p) => !fileOf(p));
