/** The Documentation of `spinoml/charts`. */
import { docHref } from "../../pages/docs/reference";
import { chartKinds } from "./generated";
import { CHART_CATEGORIES, CHART_TEXTS } from "./charts-text";
import { EXPORT_SETTINGS, FEATURES } from "./shared";
import { field, leaf, method, opt, prop, req, returns, section, staticMethod, values, type ApiItem, type DocNode } from "./model";

const IMPORT = (names: string) => `import { ${names} } from "spinoml/charts";`;
const CHART = "charts/Chart";

const KINDS = chartKinds();
const chartPath = (kind: string) => `charts/${CHART_TEXTS[kind]!.category}/${kind}`;
const KIND_VALUES = values(Object.fromEntries(KINDS.map((k) => [`"${k.kind}"`, `[${CHART_TEXTS[k.kind]!.title}](${docHref(chartPath(k.kind))}): ${CHART_TEXTS[k.kind]!.shows.charAt(0).toLowerCase()}${CHART_TEXTS[k.kind]!.shows.slice(1)}`])));

export const CONTEXT: ApiItem[] = [
  opt("dataset", "Dataset", undefined, "A dataset, for the charts of the data"),
  opt("result", "TrainingResult", undefined, "The result of a training, for the charts of a model"),
  opt("output", "ModelOutput", undefined, "A prediction, for the charts of a model on these rows", { detail: "What **predict** or `predictMany` gives. The rows must hold the true values for the charts that compare them." }),
  opt("outputsFile", "string | object", undefined, "The file that **saveOutputs** wrote: its path, its object or its bytes"),
  opt("model", "TrainedModel", undefined, "With **outputsFile**: the model, for the charts that read it (coefficients, importances…)"),
  opt("predictionRun", "string | PredictionRun", undefined, "The predictions of several models: a `PredictionRun`, or the path of its file"),
  opt("modelLabel", "string", "the first model of the run", "With **predictionRun**: which model, by its name in the run"),
];

export const REQUEST: ApiItem[] = [
  opt("columns", "ReadonlyArray<string | number>", undefined, "The columns to draw: names, or numbers from 0", { detail: "The page of each chart says how many it takes." }),
  opt("groupBy", "string | null", "null", "A column that makes groups", { detail: `Only for [Box plots](${docHref(chartPath("box_grouped"))}) and [Grouped and stacked bars](${docHref(chartPath("grouped_bars"))}): refused by the others.` }),
  opt("options", "Record<string, unknown>", "{}", "The settings of the chart, by name", { detail: "They are on the page of each chart." }),
  opt("title", "string | null", "the chart's own title", "Another title"),
  opt("signal", "AbortSignal", undefined, "Stops the work when it is aborted: **create** then throws `CancelledError`"),
];

export const FORMAT_VALUES = values({
  '"svg"': "An image, sharp at any size. `Chart.load` can draw the chart again from it",
  '"png"': "An image in pixels. Needs `@resvg/resvg-js`",
  '"pdf"': "A document. Needs `@resvg/resvg-js` and `jpeg-js`",
  '"csv"': "The values drawn, as a table",
  '"json"': "The description of the chart, for `Chart.load`",
  '"html"': "A page of its own, that works without a network",
});
const SAVE_FORMATS = "`.svg`, `.png`, `.pdf`, `.csv` (the values), `.json` (the description of the chart) or `.html` (a page of its own)";

export const CHART_DOCUMENT: ApiItem[] = [
  field("format", '"spinoml-chart"', "The kind of file", values({ '"spinoml-chart"': "The only value" })),
  field("version", "number", "The version of the format"),
  field("kind", "string", "The chart"),
  field("columns", "string[]", "The columns drawn"),
  field("groupBy", "string | null", "The column of the groups"),
  field("options", "Record<string, unknown>", "Its settings"),
  field("title", "string | null | undefined", "Its title, when you gave one"),
  field("annotations", "object[] | undefined", "Lines, bands and texts added to the chart. `Chart.create` makes none", {
    children: [
      field("type", "string", "What it is", values({ '"hline"': "A horizontal line, at **y**", '"vline"': "A vertical line, at **x**", '"band"': "A band between **from** and **to**, on **axis**", '"text"': "A **text** at **x** and **y**", '"caption"': "A **text** under the chart" })),
      field("x", "number | string", "Its place on the horizontal axis"),
      field("y", "number", "Its place on the vertical axis"),
      field("axis", '"x" | "y"', "The axis of a band", values({ '"x"': "The horizontal one", '"y"': "The vertical one" })),
      field("from, to", "number", "The limits of a band"),
      field("label", "string | undefined", "The text of a line or a band"),
      field("text", "string", "The text"),
    ],
  }),
  field("export", "object | null | undefined", "Its size", { children: [field("format", '"svg" | "png"', "The image it was made for", values({ '"svg"': "SVG", '"png"': "PNG" })), field("widthMm, heightMm", "number", "In millimetres"), field("fontSize", "number", "In points"), field("scale", "number", "Pixels of the PNG for one CSS pixel")] }),
  field("source", "object | null | undefined", "What it was drawn from", { children: [field("spinomlVersion", "string", "The version of the package"), field("datasetFingerprint", "string | null | undefined", "The fingerprint of the data"), field("runAlgorithm", "string | null | undefined", "The algorithm"), field("runSeed", "string | null | undefined", "The seed of the training")] }),
];

export const CHART_JSON: ApiItem[] = [
  field("formatVersion", "string", "The version of this description"),
  field("kind", "string", "The chart"),
  field("label", "string", "Its name, to show"),
  field("data", "unknown", "The values drawn: the page of each chart gives their fields"),
  field("option", "Record<string, unknown>", "The ECharts option, to draw it in a page"),
  field("warnings", "string[]", "Messages to read"),
];

const chartNode = section(
  "Chart",
  "Chart",
  "One chart: computed by the engine, drawn by Apache ECharts",
  () => ({
    kind: "overview",
    importCode: IMPORT("Chart"),
    intro: [
      "**create** computes its values with the engine (from a dataset, a training result or prediction outputs) and builds the ECharts option; **save** writes it as SVG, PNG, PDF, CSV, JSON or a standalone HTML page, in a style made for publications. A saved SVG, PNG, PDF or JSON file holds the chart document, so **load** draws it again, on the same data or on others.",
      `Every chart has its page, with a picture and its settings: they are listed in [spinoml/charts](${docHref("charts")}). \`listChartKinds()\` gives the same in code.`,
    ].join("\n\n"),
    example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const histogramChart = await Chart.create("histogram", { dataset }, { columns: ["income"] });`, `await histogramChart.save("income_histogram.svg");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a Chart, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("Chart"),
      intro: "A Chart has no public constructor: use `Chart.create` (a new chart) or `Chart.load` (a chart file SpinoML wrote). Every instance has the properties and methods below.",
      properties: [
        prop("kind", "string", "Which chart, for example `histogram`"),
        prop("label", "string", "Its name, to show"),
        prop("data", "unknown", "The values drawn: the page of each chart gives their fields"),
        prop("option", "EChartsOption", "The ECharts option (plain JSON): draw it with your own ECharts if you like"),
        prop("document", "ChartDocument", "What the chart is, to draw it again: its columns, its settings, its size", { children: CHART_DOCUMENT }),
        prop("warnings", "string[]", "Messages to read (rows dropped, values out of range…)"),
        staticMethod("create", "static create(kind, ctx, request?): Promise<Chart>", "Draw a chart", { href: docHref(`${CHART}/create`) }),
        staticMethod("load", "static load(file, ctx): Promise<Chart>", "Draw a saved chart again", { href: docHref(`${CHART}/load`) }),
        method("toSvg", "toSvg(settings?: ExportSettings): string", "The SVG", { href: docHref(`${CHART}/toSvg`) }),
        method("save", "save(file: string, settings?: ExportSettings): Promise<string>", "Write the chart", { href: docHref(`${CHART}/save`) }),
        method("toBuffer", "toBuffer(format: ChartFormat, settings?: ExportSettings): Promise<Uint8Array>", "The chart as the bytes of a file", { href: docHref(`${CHART}/toBuffer`) }),
        method("toJSON", "toJSON(size?: { width?: number; height?: number }): ChartJson", "The values and the ECharts option, to draw it in a page", { href: docHref(`${CHART}/toJSON`) }),
      ],
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const scatterChart = await Chart.create("scatter_trend", { dataset }, { columns: ["age", "income"], options: { colorBy: "churned" } });`, "console.log(scatterChart.kind, scatterChart.warnings);"].join("\n"),
    })),
    leaf("create", "create", "Draw a chart", () => ({
      kind: "static method",
      importCode: IMPORT("Chart"),
      intro: "Computes the chart from one source given in **ctx**. A chart that needs another source throws `UnsupportedOperationError`; columns of the wrong number or type throw `OptionError`.",
      signature: "static create(kind: string, ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;",
      params: [req("kind", "string", "Which chart", KIND_VALUES), req("ctx", "ChartContextInput", "What the chart is drawn from: the data, a training or a prediction", { detail: "Give one of **dataset**, **result**, **output**, **outputsFile** and **predictionRun**. A **dataset** can go with any of the others: the same rows, for the chart `cluster_scatter`, or other rows as they were before any preparation, for `pdp_ice`.", children: CONTEXT }), opt("request", "ChartRequestInput", "{}", "The columns, the groups, the settings and the title", { children: REQUEST })],
      returns: returns("Promise<Chart>", "The chart"),
      example: [IMPORT("Chart"), `import { LogisticRegression } from "spinoml/models";`, "", FEATURES, `const result = await new LogisticRegression().train("churned", "customers.csv", { features });`, `const rocChart = await Chart.create("roc", { result });`, `await rocChart.save("roc_curve.png", { dpi: 300 });`].join("\n"),
    })),
    leaf("load", "load", "Draw a chart file SpinoML wrote again", () => ({
      kind: "static method",
      importCode: IMPORT("Chart"),
      intro: "Reads the chart document in a `.json` file, or embedded in an `.svg`, `.png` or `.pdf` file SpinoML wrote, and draws it again on the source in **ctx**.",
      signature: "static load(file: string, ctx: ChartContextInput): Promise<Chart>;",
      params: [req("file", "string", "The chart file's path"), req("ctx", "ChartContextInput", "What the chart is drawn from", { children: CONTEXT })],
      returns: returns("Promise<Chart>", "The chart"),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers_2027.csv");`, `const histogramChart = await Chart.load("income_histogram.svg", { dataset });`, `await histogramChart.save("income_histogram_2027.svg");`].join("\n"),
    })),
    leaf("toSvg", "toSvg", "The chart as SVG text", () => ({
      kind: "method",
      importCode: IMPORT("Chart"),
      intro: "Renders the chart with ECharts' server-side renderer (publication style), with the chart document embedded. No optional package is needed.",
      signature: "toSvg(settings?: ExportSettings): string;",
      params: [opt("settings", "ExportSettings", "{}", "The size and font", { children: EXPORT_SETTINGS })],
      returns: returns("string", "The SVG"),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const boxPlotChart = await Chart.create("box_grouped", { dataset }, { columns: ["income"] });`, "const svgText = boxPlotChart.toSvg({ widthMm: 120, heightMm: 80 });", "console.log(svgText.length);"].join("\n"),
    })),
    leaf("save", "save", "Write the chart (SVG, PNG, PDF, CSV, JSON or HTML)", () => ({
      kind: "method",
      importCode: IMPORT("Chart"),
      intro: `Writes the chart; the format comes from the extension: ${SAVE_FORMATS}. PNG needs the optional package \`@resvg/resvg-js\`, PDF needs it and \`jpeg-js\`: without them, \`OptionalDependencyError\` says what to install.`,
      signature: "save(file: string, settings?: ExportSettings): Promise<string>;",
      params: [req("file", "string", "The path to write; its extension is the format"), opt("settings", "ExportSettings", "{}", "The size, font and resolution", { children: EXPORT_SETTINGS })],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const correlationChart = await Chart.create("correlation_heatmap", { dataset });`, `await correlationChart.save("correlations.pdf", { widthMm: 160, heightMm: 120, fontSize: 9 });`].join("\n"),
    })),
    leaf("toBuffer", "toBuffer", "The chart as the bytes of a file", () => ({
      kind: "method",
      importCode: IMPORT("Chart"),
      intro: "Gives the bytes **save** writes, to answer a request or store the image without a file. PNG and PDF need the same optional packages as **save**.",
      signature: "toBuffer(format: ChartFormat, settings?: ExportSettings): Promise<Uint8Array>;",
      params: [req("format", "ChartFormat", "The format of the file", FORMAT_VALUES), opt("settings", "ExportSettings", "{}", "The size, font and resolution", { children: EXPORT_SETTINGS })],
      returns: returns("Promise<Uint8Array>", "The file's bytes"),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const histogramChart = await Chart.create("histogram", { dataset }, { columns: ["income"] });`, `const imageBytes = await histogramChart.toBuffer("png", { dpi: 150 });`, "console.log(imageBytes.length);"].join("\n"),
    })),
    leaf("toJSON", "toJSON", "The values and the ECharts option, to draw the chart in a page", () => ({
      kind: "method",
      importCode: IMPORT("Chart"),
      intro: `Gives the chart as plain JSON. In the page, ECharts draws it: \`echarts.init(element).setOption(chart.option)\`. See [Display results and charts](${docHref("integrate/display")}).`,
      signature: "toJSON(size?: { width?: number; height?: number }): ChartJson;",
      params: [
        opt("size", "{ width?: number; height?: number }", "{ width: 640, height: 420 }", "The size of the element of the page, in pixels: names, legend and shapes are placed for it", {
          children: [opt("width", "number", "640", "Its width"), opt("height", "number", "420", "Its height")],
        }),
      ],
      returns: returns("ChartJson", "The chart", {
        children: CHART_JSON,
      }),
      example: [IMPORT("Chart"), `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const histogramChart = await Chart.create("histogram", { dataset }, { columns: ["income"] });`, "const responseBody = JSON.stringify(histogramChart.toJSON());", "console.log(responseBody.length);"].join("\n"),
    })),
  ],
);

export const CHART_KIND_INFO: ApiItem[] = [
  field("kind", "string", "The name to give to `Chart.create`", KIND_VALUES),
  field("label", "string", "Its name, to show"),
  field("purpose", '"data" | "model"', "What it is about", values({ '"data"': "The data", '"model"': "A model" })),
  field("doc", "string", "What it shows"),
  field("sources", 'Array<"dataset" | "result" | "outputs">', "What it can be drawn from", values({ '"dataset"': "A dataset", '"result"': "The result of a training", '"outputs"': "A prediction, or a file of predictions" })),
  field("columns", "object | null", "The columns it takes; null: none", { children: [field("min, max", "number", "How many"), field("numeric", "boolean", "true: columns of numbers only")] }),
  field("groupBy", "boolean", "Whether it takes a column that makes groups"),
  field("needsTruth", "boolean", "Whether it compares the predictions with the true values: the rows predicted must then hold them"),
  field("needsFittedModel", "boolean", "Whether it also needs the model when it is drawn from a file of predictions"),
  field("refits", "boolean", "Whether it trains the model again, which takes time"),
  field("options", "object[]", "Its settings", { children: [field("name", "string", "The name"), field("type", "string", "What it takes"), field("default", "unknown", "Its value when you leave it out"), field("choices", "unknown[] | null", "The accepted values; null when it is not a choice"), field("help", "string | null", "What it does")] }),
];

// ── A page for each chart ─────────────────────────────────────────────────

function columnsText(k: (typeof KINDS)[number]): string {
  if (!k.columns) return "It takes no **columns**.";
  const { min, max, numeric } = k.columns;
  const n = min === max ? (min === 1 ? "One column" : `${min} columns`) : min === 0 ? "Any number of columns" : `${min} to ${max} columns`;
  return `${n}${numeric ? " of numbers" : ""} in **columns**.${min === 0 ? " Without it: every numeric column." : ""}`;
}

function chartPage(k: (typeof KINDS)[number]): DocNode {
  const x = CHART_TEXTS[k.kind]!;
  const sources = [k.dataset ? "a dataset (**dataset**)" : null, k.result ? "the result of a training (**result**)" : null, k.outputs ? "a prediction (**output**, **outputsFile** or **predictionRun**)" : null].filter(Boolean);
  return leaf(k.kind, x.title, x.shows, () => ({
    kind: "chart",
    importCode: IMPORT("Chart"),
    image: k.kind,
    intro: [
      `${x.shows}. Its name is \`"${k.kind}"\`.`,
      `### When to use it\n\n${x.when}`,
      `### How to read it\n\n${x.read.map((r) => `- ${r}`).join("\n")}`,
      `### What it needs\n\n${[`- It is drawn from ${sources.join(", or ")}.`, `- ${columnsText(k)}`, k.groupBy ? "- **groupBy**: a column of categories, for one group each." : null, x.needs ? `- ${x.needs}` : null].filter(Boolean).join("\n")}`,
    ].join("\n\n"),
    signature: `Chart.create("${k.kind}", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;`,
    blocks: [
      { id: "options", title: "Settings", intro: k.options.length ? "They go in **options**, the third argument of `Chart.create`." : "This chart has no setting.", items: k.options },
      { id: "data", title: "Its values", intro: "What **data** holds, to draw it with another library or to check a number.", items: x.data },
      ...k.differences,
    ],
    example: [IMPORT("Chart"), ...x.names.split(", ").map((n) => `import { ${n} } from "spinoml/${n === "Dataset" ? "data" : "models"}";`), "", ...x.code, `await chart.save("${k.kind}.svg");`].join("\n"),
  }));
}

const categoryNodes: DocNode[] = CHART_CATEGORIES.map((c) =>
  section(
    c.id,
    c.title,
    c.summary,
    () => ({
      kind: "overview",
      importCode: IMPORT("Chart"),
      intro: c.intro,
      example: chartPage(KINDS.find((k) => CHART_TEXTS[k.kind]!.category === c.id)!).page().example!,
    }),
    Object.keys(CHART_TEXTS).filter((kind) => CHART_TEXTS[kind]!.category === c.id).map((kind) => chartPage(KINDS.find((k) => k.kind === kind)!)),
    "The charts",
  ),
);

export const chartsModule: DocNode = section(
  "charts",
  "spinoml/charts",
  "Charts, saved as SVG, PNG, PDF, CSV, JSON or HTML",
  () => ({
    kind: "overview",
    importCode: `import * as charts from "spinoml/charts";`,
    intro: [
      "`spinoml/charts` draws the charts of your data (histograms, scatter plots, correlations…) and of your models (ROC curve, confusion matrix, residuals, importances…). Their values are computed by SpinoML's engine; Apache ECharts draws them, on the server, without a browser.",
      `- \`Chart\`: one chart. **create** draws it, and **save** writes it.\n- \`listChartKinds\`: the ${KINDS.length} charts, and what each needs.`,
      `Each chart has its page, with a picture, how to read it, and its settings:\n\n${CHART_CATEGORIES.map((c) => `- ${c.title}: ${Object.entries(CHART_TEXTS).filter(([, x]) => x.category === c.id).map(([kind, x]) => `[${x.title}](${docHref(chartPath(kind))})`).join(", ")}`).join("\n")}`,
      "SVG, CSV, JSON and HTML need nothing more. PNG needs the optional package `@resvg/resvg-js`, and PDF needs it and `jpeg-js` (`npm install @resvg/resvg-js jpeg-js`). The charts are drawn by [Apache ECharts](https://echarts.apache.org) (Apache License 2.0).",
    ].join("\n\n"),
    example: [`import * as charts from "spinoml/charts";`, `import { Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const dataChartKinds = charts.listChartKinds("data");`, "console.log(dataChartKinds.map((chartKind) => chartKind.kind));", `const histogramChart = await charts.Chart.create("histogram", { dataset }, { columns: ["age"] });`, `await histogramChart.save("age_histogram.html");`].join("\n"),
  }),
  [
    chartNode,
    leaf("listChartKinds", "listChartKinds", "Every chart, and what each needs", () => ({
      kind: "function",
      importCode: IMPORT("listChartKinds"),
      intro: "Lists the charts with what each is drawn from, the columns it takes and its settings.",
      signature: 'function listChartKinds(purpose?: "data" | "model"): ChartKindInfo[];',
      params: [opt("purpose", '"data" | "model"', undefined, "Only the charts of the data, or only those of a model. Without it: both", values({ '"data"': "The charts of the data", '"model"': "The charts of a model" }))],
      returns: returns("ChartKindInfo[]", "One entry for each chart", { children: CHART_KIND_INFO }),
      example: [IMPORT("listChartKinds"), "", `const modelChartKinds = listChartKinds("model");`, "console.log(modelChartKinds.map((chartKind) => `${chartKind.kind}: ${chartKind.label}`));"].join("\n"),
    })),
    ...categoryNodes,
  ],
);

/** The example of each chart: `scripts/docs-charts.mjs` runs them, and draws the pictures of the pages. */
export const chartExamples = (): Record<string, string> => Object.fromEntries(KINDS.map((k) => [k.kind, chartPage(k).page().example!]));
