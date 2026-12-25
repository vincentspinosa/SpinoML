/**
 * The NodeJS Documentation's tree (SDK Implementation, Step 14, B T1–T2): Get Started,
 * Installation & Requirements, the code sections in the order of the package's modules, the
 * command line, Proof of scientific accuracy (shared with the No-Code view) and Useful Information.
 */
import { nodeDocHref } from "../../ui/pages/docs/reference";
import { API, preprocessingChildren } from "./generated";
import { chartsModule, cliModule } from "./pages-charts";
import { dataModule } from "./pages-data";
import { modelsModule } from "./pages-models";
import { rootModule } from "./pages-root";
import { leaf, section, type DocNode } from "./model";

const page = (id: string, title: string, summary: string, file: string): DocNode => leaf(id, title, summary, () => ({ kind: "page", importCode: "", intro: "", file }));

const preprocessingModule: DocNode = section(
  "preprocessing",
  "spinoml/preprocessing",
  `The ${API.categories.reduce((n, c) => n + c.ops.length, 0)} preprocessing steps of the No-Code Script Builder, one function each`,
  () => ({
    kind: "overview",
    importCode: `import * as preprocessing from "spinoml/preprocessing";`,
    intro: [
      "`spinoml/preprocessing` holds every step of No-Code's Script Builder as a function: `scaleStandard`, `imputeKnn`, `oneHot`, `dateParts`, `join`… Each one takes a `Dataset` and its options (the step's parameters, in snake_case), and returns a new version of the dataset; the input is kept as it was.",
      "The functions are grouped in sub-modules, one per Script Builder category (`spinoml/preprocessing/scaling`, `spinoml/preprocessing/missing`…). `spinoml/preprocessing` exports them all, and each category as a namespace object too: `preprocessing.scaling.scaleStandard`.",
      `Called directly on a dataset, a step that learns from the data (a scaler, an imputer, an encoder) learns from every row: fine to explore, not to evaluate a model. To prepare data for a model, put the steps in a [DataScript](${nodeDocHref("data/DataScript")}) that splits first: the steps then learn from the training part only.`,
    ].join("\n\n"),
    example: [`import * as preprocessing from "spinoml/preprocessing";`, `import { Dataset } from "spinoml/data";`, "", `const raw_dataset = await Dataset.load("customers.csv");`, `const imputed_dataset = await preprocessing.imputeSimple(raw_dataset, { columns: ["income"], strategy: "median" });`, `const new_dataset = await preprocessing.scaling.scaleStandard(imputed_dataset, { columns: ["age", "income"] });`, "console.log(new_dataset.lineage);"].join("\n"),
  }),
  preprocessingChildren(),
);

let cached: DocNode[] | null = null;

/** The NodeJS Documentation, in menu order (built once). */
export function nodeTree(): DocNode[] {
  return (cached ??= buildTree());
}

function buildTree(): DocNode[] {
  return [
    page("start", "Get Started", "Install the package and run a first project, from a dataset to predictions", "nodejs/start"),
    page("install", "Installation & Requirements", "Node.js 22, ES modules, TypeScript, optional packages, the command line, worker threads", "nodejs/install"),
    rootModule,
    dataModule,
    preprocessingModule,
    modelsModule,
    chartsModule,
    cliModule,
    page("accuracy", "Proof of scientific accuracy", "How the numbers are proven to match the reference libraries", "accuracy"),
    page("info", "Useful Information", "Privacy, capacity, reproducibility, file formats, licence and credits", "nodejs/info"),
  ];
}
