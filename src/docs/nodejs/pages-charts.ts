/** The NodeJS Documentation's `spinoml/charts` module and the command line (SDK Implementation, Step 14, B). */
import { docHref, nodeDocHref } from "../../ui/pages/docs/reference";
import { chartKindItems } from "./generated";
import { EXPORT_SETTINGS } from "./shared";
import { field, leaf, method, opt, prop, req, returns, section, staticMethod, type ApiItem, type DocNode } from "./model";

const IMPORT = (names: string) => `import { ${names} } from "spinoml/charts";`;
const CHART = "charts/Chart";

const CONTEXT: ApiItem[] = [
  opt("dataset", "Dataset", undefined, "A dataset: the data charts"),
  opt("result", "TrainingResult", undefined, "A training: the model charts, and the charts that refit the model (learning curves…)"),
  opt("output", "ModelOutput", undefined, "A prediction (`predict` or `predictMany`): its outputs on the predicted rows"),
  opt("outputs_file", "string", undefined, "A model outputs file (Train › Download outputs, Predict › Download outputs)"),
  opt("model", "TrainedModel", undefined, "With **outputs_file**: the trained model, for the charts that read the fitted model"),
  opt("prediction_run", "string | PredictionRun", undefined, "A prediction run (a file's path, or a PredictionRun): one model's outputs on the predicted rows"),
  opt("model_label", "string", "the run's first model", "With **prediction_run**: which model, by its label in the run"),
];

const REQUEST: ApiItem[] = [
  opt("columns", "ReadonlyArray<string | number>", undefined, "The columns drawn (names or 0-based indexes); each kind says how many it takes"),
  opt("group_by", "string | null", "null", "A column whose levels are drawn as separate series (kinds that accept it)"),
  opt("facet_by", "string | null", "null", "One panel per level of this column (data charts only)"),
  opt("options", "Record<string, unknown>", "{}", "The kind's options, by name (see the kinds in Instantiate)"),
  opt("title", "string | null", "the kind's title", "The chart's title"),
];

const SAVE_FORMATS = "`.svg`, `.png`, `.pdf` (the chart document embedded, so `Chart.load` draws it again), `.csv` (the values), `.json` (the chart document) or `.html` (a standalone page)";

const chartNode = section(
  "Chart",
  "Chart",
  "One chart, as Visualize Data draws it: computed by the engine, drawn by ECharts",
  () => ({
    kind: "overview",
    importCode: IMPORT("Chart"),
    intro: [
      "A **Chart** is one of Visualize Data's charts. **Chart.create** computes its values with the engine (from a dataset, a training result or prediction outputs) and builds the ECharts option; **save** writes it as SVG, PNG, PDF, CSV, JSON or a standalone HTML page, with No-Code's publication style. A saved SVG, PNG, PDF or JSON file holds the chart document, so **Chart.load** draws the same chart again.",
      `The 52 kinds and their options are listed in Instantiate, and \`listChartKinds()\` gives them in code. The same in the No-Code version: [Visualize Data](${docHref("visualize")}).`,
    ].join("\n\n"),
    example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const histogram_chart = await Chart.create("histogram", { dataset }, { columns: ["income"] });`, `await histogram_chart.save("income_histogram.svg");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a Chart, everything it holds, and every chart kind", () => ({
      kind: "instantiate",
      importCode: IMPORT("Chart"),
      intro: "A Chart has no public constructor: use **Chart.create** (a new chart) or **Chart.load** (a chart file SpinoML wrote). Every instance has the properties and methods below; the chart kinds follow.",
      properties: [
        prop("kind", "string", 'The chart kind, for example "histogram"'),
        prop("label", "string", "The kind's name"),
        prop("data", "unknown", "The computed values the chart draws (null for a faceted chart)"),
        prop("option", "EChartsOption", "The ECharts option (plain JSON): draw it with your own ECharts if you like"),
        prop("document", "ChartDocument", "The chart document (`spinoml-chart`): what the chart is, to draw it again"),
        prop("warnings", "string[]", "Messages to read (rows dropped, values out of range…)"),
        staticMethod("create", "static create(kind, ctx, request?): Promise<Chart>", "Draw a chart", { href: nodeDocHref(`${CHART}/create`) }),
        staticMethod("load", "static load(file, ctx): Promise<Chart>", "Draw a saved chart again", { href: nodeDocHref(`${CHART}/load`) }),
        method("toSvg", "toSvg(settings?: ExportSettings): string", "The SVG", { href: nodeDocHref(`${CHART}/toSvg`) }),
        method("save", "save(file: string, settings?: ExportSettings): Promise<string>", "Write the chart", { href: nodeDocHref(`${CHART}/save`) }),
      ],
      blocks: [{ id: "kinds", title: "Chart kinds", intro: "The `kind` of `Chart.create`. Each one says what it is drawn from, the columns it takes, and its options (`request.options`).", items: chartKindItems() }],
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const scatter_chart = await Chart.create("scatter", { dataset }, { columns: ["age", "income"], group_by: "churned" });`, "console.log(scatter_chart.kind, scatter_chart.warnings);"].join("\n"),
    })),
    leaf("create", "create", "Draw a chart, as Visualize Data does", () => ({
      kind: "static method",
      importCode: IMPORT("Chart"),
      intro: "Computes the chart from one source given in `ctx`. A kind that needs another source, or columns of the wrong number or type, throws `OptionError`.",
      signature: "static create(kind: string, ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;",
      params: [req("kind", "string", "The chart kind (Instantiate lists them; `listChartKinds()` too)"), req("ctx", "ChartContextInput", "What the chart is drawn from: one source", { children: CONTEXT }), opt("request", "ChartRequestInput", "{}", "The columns, grouping, facets, options and title", { children: REQUEST })],
      returns: returns("Promise<Chart>", "The chart"),
      example: [IMPORT("Chart"), `import { LogisticRegression } from "spinoml/models";`, "", `const result = await new LogisticRegression().train("churned", "customers.csv");`, `const roc_chart = await Chart.create("roc", { result });`, `await roc_chart.save("roc_curve.png", { dpi: 300 });`].join("\n"),
    })),
    leaf("load", "load", "Draw a chart file SpinoML wrote again", () => ({
      kind: "static method",
      importCode: IMPORT("Chart"),
      intro: "Reads the chart document in a `.json` file, or embedded in an `.svg`, `.png` or `.pdf` file SpinoML wrote, and draws it again on the source in `ctx`. The file can also be a ZIP the website downloaded with one chart in it.",
      signature: "static load(file: string, ctx: ChartContextInput): Promise<Chart>;",
      params: [req("file", "string", "The chart file's path"), req("ctx", "ChartContextInput", "What the chart is drawn from", { children: CONTEXT })],
      returns: returns("Promise<Chart>", "The chart"),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers_2027.csv");`, `const histogram_chart = await Chart.load("income_histogram.svg", { dataset });`, `await histogram_chart.save("income_histogram_2027.svg");`].join("\n"),
    })),
    leaf("toSvg", "toSvg", "The chart as SVG text", () => ({
      kind: "method",
      importCode: IMPORT("Chart"),
      intro: "Renders the chart with ECharts' server-side renderer (publication style), with the chart document embedded. No optional package is needed.",
      signature: "toSvg(settings?: ExportSettings): string;",
      params: [opt("settings", "ExportSettings", "{}", "The size and font", { children: EXPORT_SETTINGS })],
      returns: returns("string", "The SVG"),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const boxplot_chart = await Chart.create("boxplot", { dataset }, { columns: ["income"] });`, "const svg_text = boxplot_chart.toSvg({ width_mm: 120, height_mm: 80 });", "console.log(svg_text.length);"].join("\n"),
    })),
    leaf("save", "save", "Write the chart (SVG, PNG, PDF, CSV, JSON or HTML)", () => ({
      kind: "method",
      importCode: IMPORT("Chart"),
      intro: `Writes the chart; the format comes from the extension: ${SAVE_FORMATS}. PNG needs the optional package \`@resvg/resvg-js\`, PDF needs it and \`jpeg-js\`: without them, \`OptionalDependencyError\` says what to install.`,
      signature: "save(file: string, settings?: ExportSettings): Promise<string>;",
      params: [req("file", "string", "The path to write; its extension is the format"), opt("settings", "ExportSettings", "{}", "The size, font and resolution", { children: EXPORT_SETTINGS })],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const correlation_chart = await Chart.create("correlation_heatmap", { dataset });`, `await correlation_chart.save("correlations.pdf", { width_mm: 160, height_mm: 120, font_size: 9 });`].join("\n"),
    })),
  ],
);

const dashboardNode = section(
  "Dashboard",
  "Dashboard",
  "Several charts saved together, as Visualize Data downloads a dashboard",
  () => ({
    kind: "overview",
    importCode: IMPORT("Dashboard"),
    intro: "A **Dashboard** groups charts and saves them together, one image file each, named `NN_<title or kind>.<format>` as Visualize Data's dashboard download names them.",
    example: [IMPORT("Chart, Dashboard"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const dashboard = new Dashboard("Customers");`, `dashboard.add(await Chart.create("histogram", { dataset }, { columns: ["age"] }));`, `dashboard.add(await Chart.create("histogram", { dataset }, { columns: ["income"] }));`, `const written_paths = await dashboard.save("customers_dashboard", { format: "svg" });`, "console.log(written_paths);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "Create a dashboard, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("Dashboard"),
      intro: "`new Dashboard(name)` creates an empty dashboard.",
      signature: "new Dashboard(name?: string);",
      params: [opt("name", "string", '"dashboard"', "The dashboard's name")],
      properties: [prop("name", "string", "Its name"), prop("charts", "Chart[]", "Its charts, in order"), method("add", "add(chart: Chart): this", "Add a chart", { href: nodeDocHref("charts/Dashboard/add") }), method("save", "save(directory, options?): Promise<string[]>", "Write every chart", { href: nodeDocHref("charts/Dashboard/save") })],
      example: [IMPORT("Dashboard"), "", `const dashboard = new Dashboard("Customers");`, "console.log(dashboard.name, dashboard.charts.length);"].join("\n"),
    })),
    leaf("add", "add", "Add a chart", () => ({
      kind: "method",
      importCode: IMPORT("Dashboard"),
      intro: "Adds a chart at the end. Returns the dashboard, so calls can be chained.",
      signature: "add(chart: Chart): this;",
      params: [req("chart", "Chart", "The chart")],
      returns: returns("this", "The same dashboard"),
      example: [IMPORT("Chart, Dashboard"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const age_chart = await Chart.create("histogram", { dataset }, { columns: ["age"] });`, `const dashboard = new Dashboard("Customers").add(age_chart);`, "console.log(dashboard.charts.length);"].join("\n"),
    })),
    leaf("save", "save", "Write every chart, one file each", () => ({
      kind: "method",
      importCode: IMPORT("Dashboard"),
      intro: "Writes every chart into `directory` (made when missing), one image file each.",
      signature: 'save(directory: string, options?: { format?: "png" | "svg" | "pdf"; settings?: ExportSettings }): Promise<string[]>;',
      params: [req("directory", "string", "The folder"), opt("options", "{ format?, settings? }", "{}", "The format and the export settings", { children: [opt("format", '"png" | "svg" | "pdf"', '"png"', "The files' format"), opt("settings", "ExportSettings", "{}", "The size, font and resolution", { children: EXPORT_SETTINGS })] })],
      returns: returns("Promise<string[]>", "The paths written"),
      example: [IMPORT("Chart, Dashboard"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const dashboard = new Dashboard("Customers").add(await Chart.create("histogram", { dataset }, { columns: ["age"] }));`, `const written_paths = await dashboard.save("customers_dashboard", { format: "pdf" });`, "console.log(written_paths);"].join("\n"),
    })),
  ],
);

const CHART_KIND_INFO: ApiItem[] = [
  field("kind", "string", "The kind"),
  field("label", "string", "Its name"),
  field("purpose", '"data" | "model"', "A data chart or a model chart"),
  field("doc", "string", "What it shows"),
  field("sources", 'Array<"dataset" | "result" | "outputs">', "What it is drawn from"),
  field("columns", "{ min: number; max: number; numeric: boolean } | null", "The columns it takes (null: none)"),
  field("group_by", "boolean", "It accepts a column to group by"),
  field("can_facet", "boolean", "It can be split into facets"),
  field("needs_truth", "boolean", "It compares predictions with the true values (outputs need them)"),
  field("needs_fitted_model", "boolean", "From outputs it also needs the fitted model (`model`)"),
  field("refits", "boolean", "It refits the model (slow): from a training result only"),
  field("options", "Array<{ name, type, default, choices }>", "Its options"),
];

export const chartsModule: DocNode = section(
  "charts",
  "spinoml/charts",
  "Visualize Data: charts and dashboards, saved as SVG, PNG, PDF, CSV, JSON or HTML",
  () => ({
    kind: "overview",
    importCode: `import * as charts from "spinoml/charts";`,
    intro: [
      "`spinoml/charts` is No-Code's Visualize Data: the same 52 chart kinds, computed by the same engine, drawn with Apache ECharts in No-Code's publication style.",
      "- **Chart**: one chart; **Chart.create** draws it, **save** writes it.\n- **Dashboard**: several charts saved together.\n- **listChartKinds**: every kind, and what each needs.",
      "SVG, CSV, JSON and HTML need nothing more. PNG needs the optional package `@resvg/resvg-js`, and PDF needs it and `jpeg-js` (`npm install @resvg/resvg-js jpeg-js`). The charts are drawn by [Apache ECharts](https://echarts.apache.org) (Apache License 2.0).",
    ].join("\n\n"),
    example: [`import * as charts from "spinoml/charts";`, `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const data_chart_kinds = charts.listChartKinds("data");`, "console.log(data_chart_kinds.map((chart_kind) => chart_kind.kind));", `const histogram_chart = await charts.Chart.create("histogram", { dataset }, { columns: ["age"] });`, `await histogram_chart.save("age_histogram.html");`].join("\n"),
  }),
  [
    chartNode,
    dashboardNode,
    leaf("listChartKinds", "listChartKinds", "Every chart kind, and what each needs", () => ({
      kind: "function",
      importCode: IMPORT("listChartKinds"),
      intro: "Lists Visualize Data's chart kinds with what each is drawn from, the columns it takes and its options.",
      signature: 'function listChartKinds(purpose?: "data" | "model"): ChartKindInfo[];',
      params: [opt("purpose", '"data" | "model"', undefined, "Only the data charts, or only the model charts (omitted: both)")],
      returns: returns("ChartKindInfo[]", "One entry per kind", { children: CHART_KIND_INFO }),
      example: [IMPORT("listChartKinds"), "", `const model_chart_kinds = listChartKinds("model");`, "console.log(model_chart_kinds.map((chart_kind) => `${chart_kind.kind}: ${chart_kind.label}`));"].join("\n"),
    })),
  ],
);

// ── Command line ──────────────────────────────────────────────────────────

const RUN = "npx spinoml";
const arg = (name: string, summary: string, required = true): ApiItem => ({ name, kind: "argument", required, summary });
const flag = (name: string, type: string, summary: string, def?: string): ApiItem => ({ name, kind: "flag", type, required: false, ...(def ? { default: def } : {}), summary });

const command = (id: string, summary: string, body: { usage: string; intro: string; params: ApiItem[]; example: string }): DocNode =>
  leaf(id, id, summary, () => ({ kind: "command", importCode: `${RUN} ${id} --help`, intro: body.intro, signature: body.usage, params: body.params, example: body.example }));

export const cliModule: DocNode = section(
  "cli",
  "Command line",
  "The spinoml command: run, fix, print, profile, train, predict and chart from a terminal",
  () => ({
    kind: "overview",
    importCode: `${RUN} --help`,
    intro: [
      "The package installs the **spinoml** command: the SDK's main functions from a terminal, without writing code. In a project where `spinoml` is installed, run it with `npx spinoml`; installed globally (`npm install -g spinoml`), with `spinoml`.",
      "`<data>` is a CSV, TSV or TXT file. **Exit codes**: 0 done, 1 error, 2 cancelled, 3 paused (the checkpoint and the command that resumes it are printed). `spinoml --version` prints the SDK's and the engine's versions.",
    ].join("\n\n"),
    example: [`${RUN} fix messy_customers.csv -o customers.csv`, `${RUN} train random_forest_classifier churned customers.csv -o churn_model.json`, `${RUN} predict churn_model.json new_customers.csv -o predictions.csv`].join("\n"),
  }),
  [
    command("run", "Run a preprocessing script on data", {
      usage: "spinoml run <script.json> <data...> [-o output]",
      intro: "Runs a script file (No-Code's Download Script, or `DataScript.save`) on the data, as `Data.run` does.",
      params: [arg("<script.json>", "The script file"), arg("<data...>", "One or more data files (the script's inputs A, B…)"), flag("-o", "path", "Where to write the result (a base name for split parts); omitted: nothing is written")],
      example: `${RUN} run customers_script.json customers.csv -o customers_prepared.csv`,
    }),
    command("fix", "Fix a file No-Code cannot import as it is", {
      usage: "spinoml fix <data> [-o output] [--drop-empty] [--steps fix.json] [--save-script fix.json]",
      intro: "Runs `fixData` on the file: prints the problems found and the steps applied.",
      params: [arg("<data>", "The data file"), flag("-o", "path", "Where to write the fixed file"), flag("--drop-empty", "flag", "Drop fully empty rows and columns (off by default: missing values are better handled by a DataScript's imputation steps)"), flag("--steps", "path", "Replay the steps of a Fix script file"), flag("--save-script", "path", "Write the Fix script of what ran")],
      example: `${RUN} fix messy_customers.csv -o customers.csv --save-script customers_fix.json`,
    }),
    command("print", "Print the data as a table", {
      usage: "spinoml print <data> [--rows 20] [--start 0] [--step 1] [--include a,b] [--exclude c]",
      intro: "Runs `printDataset` on the file.",
      params: [arg("<data>", "The data file"), flag("--rows", "number", "The rows printed", "20"), flag("--start", "number", "The first row (negative counts from the end)", "0"), flag("--step", "number", "Every n-th row", "1"), flag("--include", "a,b", "Only these columns (comma-separated)"), flag("--exclude", "c", "Every column but these")],
      example: `${RUN} print customers.csv --rows 10 --include age,income,churned`,
    }),
    command("profile", "Print the data's profile", {
      usage: "spinoml profile <data> [--save profile.json]",
      intro: "Runs `printProfile` on the file.",
      params: [arg("<data>", "The data file"), flag("--save", "path", "Also write the profile (.json or .csv), as `saveProfile`")],
      example: `${RUN} profile customers.csv --save customers_profile.json`,
    }),
    command("train", "Train a model and write its file", {
      usage: "spinoml train <model_id> <target|-> <data> [--params params.json] [--features a,b | --exclude-features c] [--config training_config.json] [--checkpoint-every N --checkpoint-dir DIR] [--resume checkpoint.json] [-o model.json] [--no-signals]",
      intro: "Trains as `model.train` does and prints the summary. **Ctrl+C** once pauses a pausable training (the MLP; otherwise it cancels), twice stops it at once.",
      params: [
        arg("<model_id>", 'The algorithm id, for example "logistic_regression"'),
        arg("<target|->", 'The target column; "-" for no target (clustering, anomaly detection, PCA)'),
        arg("<data>", "The data file"),
        flag("--params", "path", "A JSON file of the model's parameters (snake_case)"),
        flag("--features", "a,b", "Only these feature columns"),
        flag("--exclude-features", "c", "Every feature column but these"),
        flag("--config", "path", "A training configuration file"),
        flag("--checkpoint-every", "N", "Write a checkpoint every N epochs (with --checkpoint-dir)"),
        flag("--checkpoint-dir", "DIR", "The checkpoints' folder"),
        flag("--resume", "path", "Continue from a checkpoint file"),
        flag("-o", "path", "Where to write the model file"),
        flag("--no-signals", "flag", "Do not handle Ctrl+C"),
      ],
      example: `${RUN} train mlp churned customers.csv --params mlp_params.json --checkpoint-every 50 --checkpoint-dir checkpoints -o churn_mlp.json`,
    }),
    command("predict", "Predict new rows with a model file", {
      usage: "spinoml predict <model.json> <data> [--rows 0:50:2 | 1,5,-1] [--threshold t] [--data-state raw|preprocessed] [-o predictions.csv]",
      intro: "Runs `trained_model.predict` and prints the predictions (and the metrics when the rows hold the target).",
      params: [arg("<model.json>", "The model file"), arg("<data>", "The data file"), flag("--rows", "start:stop:step | i,j,k", "The rows: a Python-style slice or a list of indexes"), flag("--threshold", "number", "Binary classification threshold"), flag("--data-state", "raw | preprocessed", "Whether the rows are as imported or already preprocessed"), flag("-o", "path", "Where to write the predictions CSV")],
      example: `${RUN} predict churn_model.json new_customers.csv --rows 0:100 -o predictions.csv`,
    }),
    command("chart", "Draw a chart and write it", {
      usage: "spinoml chart <kind> <data> [--model model.json] [--columns a,b] [--group-by c] [--facet-by c] [--option key=value]... -o chart.svg",
      intro: "Draws a chart as `Chart.create` does and writes it (the format from the extension).",
      params: [arg("<kind>", "The chart kind"), arg("<data>", "The data file"), flag("--model", "path", "A model file: the chart is drawn from the model's predictions on the data (the model charts)"), flag("--columns", "a,b", "The columns"), flag("--group-by", "c", "A column to group by"), flag("--facet-by", "c", "One panel per level of this column"), flag("--option", "key=value", "A chart option (repeatable)"), { name: "-o", kind: "flag", type: "path", required: true, summary: "The file to write (.svg, .png, .pdf, .csv, .json or .html)" }],
      example: `${RUN} chart histogram customers.csv --columns income --option bin_count=30 -o income_histogram.svg`,
    }),
  ],
);
