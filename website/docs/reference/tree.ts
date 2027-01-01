/** The Documentation's tree, in menu order. */
import { docHref } from "../../pages/docs/reference";
import { API, preprocessingChildren } from "./generated";
import { chartsModule } from "./pages-charts";
import { dataModule } from "./pages-data";
import { modelsModule } from "./pages-models";
import { rootModule } from "./pages-root";
import { typesNode } from "./types";
import { section, textPage, type DocNode } from "./model";

const preprocessingModule: DocNode = section(
  "preprocessing",
  "spinoml/preprocessing",
  `The ${API.categories.reduce((n, c) => n + c.ops.length, 0)} preprocessing steps, one function each`,
  () => ({
    kind: "overview",
    importCode: `import * as preprocessing from "spinoml/preprocessing";`,
    intro: [
      "`spinoml/preprocessing` holds every preprocessing step as a function: `scaleStandard`, `imputeKnn`, `oneHot`, `dateParts`, `join`… Each one takes a `Dataset` and its options (the step's parameters), and returns a new version of the dataset; the input is kept as it was.",
      "The functions are grouped in sub-modules, one per category (`spinoml/preprocessing/scaling`, `spinoml/preprocessing/missing`…). `spinoml/preprocessing` exports them all, and each category as a namespace object too: `preprocessing.scaling.scaleStandard`.",
      `Called directly on a dataset, a step that learns from the data (a scaler, an imputer, an encoder) learns from every row: fine to explore, not to evaluate a model. To prepare data for a model, put the steps in a [DataScript](${docHref("data/DataScript")}) that splits first: the steps then learn from the training part only.`,
    ].join("\n\n"),
    example: [`import * as preprocessing from "spinoml/preprocessing";`, `import { Dataset } from "spinoml/data";`, "", `const rawDataset = await Dataset.load("customers.csv");`, `const imputedDataset = await preprocessing.imputeSimple(rawDataset, { columns: ["income"], strategy: "median" });`, `const newDataset = await preprocessing.scaling.scaleStandard(imputedDataset, { columns: ["age", "income"] });`, "console.log(newDataset.lineage);"].join("\n"),
  }),
  preprocessingChildren(),
);

const integrateModule: DocNode = {
  id: "integrate",
  title: "Integrate SpinoML in an application",
  summary: "Predict from JSON rows, serve an API, use Next.js or Electron, store models, draw charts, deploy",
  page: () => ({ kind: "page", importCode: "", intro: "", file: "integrate/overview" }),
  children: [
    textPage("json-rows", "Predict from JSON rows", "Give a model the rows of a request, and send its answer back", "integrate/json-rows"),
    textPage("validation", "Validate the input", "Check a request with the model's schema, or build a form from it", "integrate/validation"),
    textPage("http-api", "An HTTP API", "A prediction server with Node.js, Express or Fastify", "integrate/http-api"),
    textPage("nextjs", "Next.js", "A route that predicts, and a page that shows a chart", "integrate/nextjs"),
    textPage("electron", "Electron", "Train and predict in a desktop application", "integrate/electron"),
    textPage("background-jobs", "Background jobs, progress and cancellation", "Long trainings: a queue, a progress bar, a stop button", "integrate/background-jobs"),
    textPage("storage", "Store models and datasets", "Keep them in a database or in object storage", "integrate/storage"),
    textPage("display", "Display results and charts", "Metrics, tables, reports and charts in your own interface", "integrate/display"),
    textPage("performance", "Speed and memory", "Worker threads, warm-up, the checks you can skip, and how much data fits in memory", "integrate/performance"),
    textPage("bundlers", "Bundlers", "esbuild, webpack, Rollup, Vite: what works, and what to set", "integrate/bundlers"),
    textPage("deploy", "Deploy", "A server, Docker, and serverless platforms", "integrate/deploy"),
  ],
};

let cached: DocNode[] | null = null;

/** The Documentation, in menu order (built once). */
export function docsTree(): DocNode[] {
  return (cached ??= [
    textPage("start", "Get Started", "Install the package, and go from a dataset to predictions", "start"),
    textPage("install", "Installation & Requirements", "Node.js, TypeScript, optional packages, worker threads", "install"),
    integrateModule,
    { ...rootModule, children: [...rootModule.children!, typesNode()] },
    dataModule,
    preprocessingModule,
    modelsModule,
    chartsModule,
    textPage("scikit-learn", "For scikit-learn users", "scikit-learn's functions, classes and parameters, with SpinoML's names", "scikit-learn"),
    textPage("accuracy", "Proof of scientific accuracy", "How the numbers are proven to match the reference libraries", "accuracy"),
    textPage("info", "Useful Information", "Privacy, capacity, reproducibility, file formats, licence and credits", "info"),
  ]);
}
