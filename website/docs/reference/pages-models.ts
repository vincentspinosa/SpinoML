/** The Documentation of `spinoml/models`. */
import { docHref } from "../../pages/docs/reference";
import { API, modelClassNodes } from "./generated";
import { DIRECTION_VALUES, FAMILY_VALUES, FEATURES, INPUT_SCHEMA, LIFECYCLE_OPTIONS, METRIC_SUMMARY, MODEL_IDENTITY, MODEL_OUTPUT, PARAMETER_INFO, PREDICT_OPTIONS, PROTOCOL, ROW_SELECTION, ROWS_DETAIL, TASK_VALUES, TRAINING_PROGRESS, TRAIN_OPTIONS, ZIP_NOTE } from "./shared";
import { field, leaf, method, opt, prop, req, returns, section, staticMethod, textPage, values, type ApiBlock, type ApiItem, type DocNode, type PageKind } from "./model";

const IMPORT = (names: string) => `import { ${names} } from "spinoml/models";`;
const LOAD = `import { Dataset } from "spinoml/data";`;

const view = (base: string, id: string, title: string, summary: string, kind: PageKind, body: { names: string; intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; blocks?: ApiBlock[]; example: string }): DocNode =>
  leaf(id, title, summary, () => ({ kind, importCode: IMPORT(body.names), intro: body.intro, signature: body.signature, params: body.params ?? [], returns: body.returns, ...(body.blocks ? { blocks: body.blocks } : {}), example: body.example }));

const TARGET = req("target", "string | number | null | undefined", "The column to predict", { detail: "A column name or 0-based index. `null`: no target (the unsupervised algorithms: clustering, anomaly detection). A target given to them is not shown to the model: it is only compared with what the model found (metrics `ari` and `anomaly_roc_auc`). `undefined`: the training configuration's target, else the dataset's target role." });
const DATA = req("data", "string | Dataset", "The training data: a Dataset, or a file's path");

const MODEL_ID_VALUES = values(Object.fromEntries(API.models.map((m) => [`"${m.id}"`, `\`${m.cls}\`${m.baseline ? " (a baseline)" : ""}`])));
export const ALGORITHM_INFO: ApiItem[] = [
  field("algorithmId", "string", "Its id", MODEL_ID_VALUES),
  field("label", "string", "Its name, to show"),
  field("family", "string", "What it does", FAMILY_VALUES),
  field("needsTarget", "boolean", "Whether it needs a column to predict"),
  field("baseline", "boolean", "Whether it is a baseline, a model that learns nothing"),
];

export const PREFLIGHT: ApiItem[] = [
  field("ok", "boolean", "true: nothing stops the training"),
  field("blockers", "object[]", "What stops it", {
    children: [
      field("id", "string", "Which problem", values({
        '"target"': "The model needs a column to predict",
        '"task"': "Say whether the target holds classes or quantities (**task**)",
        '"fit"': "The model does not do this task",
        '"features"': "There is no column to learn from",
        '"non_numeric"': "Some columns are not numbers: encode them, or leave them out",
      })),
      field("text", "string", "The message to show"),
    ],
  }),
  field("datasetProblems", "object[]", "What to look at in the data. It does not stop the training", {
    children: [
      field("id", "string", "Which problem", values({
        '"missing"': "Missing values",
        '"non_numeric"': "Columns that are not numbers",
        '"unscaled"': "Columns on very different scales, for a model that is sensitive to them",
        '"imbalance"': "A class with few rows",
        '"target-missing"': "Rows where the target is missing: they are left out, with a warning",
        '"target-single"': "The target has only one value: there is nothing to learn",
        '"size"': "The dataset is large: the training may be slow, or lack memory",
      })),
      field("text", "string", "The message to show"),
    ],
  }),
  field("memory", "object", "The memory the training needs", { children: [field("size", "string", "The estimate, such as `12 MiB`"), field("warning", "string | null", "What to know when it is large")] }),
  field("task", '"regression" | "classification" | "unsupervised" | null', "The task the training would do", values({ '"regression"': "Predict a quantity", '"classification"': "Predict a class", '"unsupervised"': "No target", null: "It can't be decided: give **task**" })),
];

export const SEARCH_RANGE: ApiItem[] = [
  req("kind", '"list" | "uniform" | "log_uniform" | "int_uniform"', "How the values are chosen", values({
    '"list"': "Among **values**",
    '"uniform"': "A decimal number between **low** and **high**",
    '"log_uniform"': "The same, with as many draws between 0.01 and 0.1 as between 0.1 and 1. For a strength or a learning rate",
    '"int_uniform"': "A whole number between **low** and **high**",
  })),
  opt("low", "number", undefined, "The smallest value, for the three ranges"),
  opt("high", "number", undefined, "The largest value, for the three ranges"),
  opt("values", "unknown[]", undefined, 'The values to try, for `"list"`'),
];
export const SEARCH_OPTIONS: ApiItem[] = [
  req("spaces", "Record<string, unknown[] | SearchRange>", "The settings to search, by name, with the values to try", { detail: "The names are those of the model's parameters. Give a list, `{ maxDepth: [4, 8, null] }`, or a range, `{ C: { kind: \"log_uniform\", low: 0.01, high: 100 } }`. A grid takes lists only.", children: SEARCH_RANGE }),
  opt("strategy", '"grid" | "random"', '"grid"', "Which candidates are tried", values({ '"grid"': "Every combination of the values", '"random"': "Combinations drawn at random, as many as **iterations**" })),
  opt("iterations", "number", "10", 'How many candidates, for `"random"`', { detail: "A whole number ≥ 1." }),
  opt("metric", "string", '"auto"', "The metric that chooses the best candidate", { detail: `\`"auto"\`: the main metric of the task. Otherwise the id of a metric, such as \`"roc_auc"\` or \`"mae"\`: [Metrics](${docHref("models/metrics")}) gives them all.` }),
];

export const SEARCH_TRIAL: ApiItem[] = [
  field("index", "number", "Its position, from 0"),
  field("params", "Record<string, unknown>", "The settings tried"),
  field("score", "number | null", "Its score; null when it failed"),
  field("std", "number | null", "The standard deviation of the score over the fits"),
  field("error", "string | null", "Why it failed"),
  field("ms", "number", "Its time in milliseconds"),
];
export const SEARCH_RESULT: ApiItem[] = [
  field("algorithmId", "string", "The algorithm"),
  field("strategy", '"grid" | "random"', "How the candidates were chosen", values({ '"grid"': "Every combination", '"random"': "Drawn at random" })),
  field("metric", "string", "The metric that chose the best one"),
  field("higherIsBetter", "boolean", "Whether a larger score is better"),
  field("evalSet", "string", "The rows the scores come from: `test` or `validation`"),
  field("trials", "SearchTrialView[]", "Every candidate", { children: SEARCH_TRIAL }),
  field("bestIndex", "number | null", "The position of the best candidate in **trials**"),
  field("tiedBest", "number[]", "The candidates with the same score as the best one"),
  field("bestParams", "Record<string, unknown> | null", "The best settings"),
  field("bestScore", "number | null", "The best score"),
  field("best", "TrainingResult | null", "The best candidate, trained and measured again; null when every candidate failed"),
  { name: "useBest", kind: "method", signature: "useBest(): Model", summary: "A model with the best settings, not trained: the other settings are those of your model" },
];

// ── Model ─────────────────────────────────────────────────────────────────

const MODEL = "models/Model";
const modelNode = section(
  "Model",
  "Model",
  "What every model class shares: train, search, preflight, saveConfig, and the class's static methods",
  () => ({
    kind: "overview",
    importCode: IMPORT("Model"),
    intro: [
      "`Model` is the class every model class extends (`LogisticRegression`, `RandomForestClassifier`, `KMeans`…): its methods are documented once, here. A Model is an algorithm and its parameters, not trained yet.",
      "- **train** trains the model, measures it on rows it has not seen, and returns a `TrainingRun`; awaiting it gives a `TrainingResult`.\n- **search** runs a hyperparameter search.\n- **preflight** says what would stop a training, without running it.\n- **saveConfig** and `Model.fromConfig` write and read a model configuration file (the algorithm and its settings, without a training).\n- `Model.load` reads a trained model file and `Model.fromJSON` a trained model from memory (`TrainedModel`); `Model.list` and `Model.fitting` list the algorithms.",
    ].join("\n\n"),
    example: [IMPORT("LogisticRegression, Model"), LOAD, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, "const model = new LogisticRegression();", `const result = await model.train("churned", trainingDataset, { features });`, "console.log(result.summary);", `await result.model.save("churn_model.json");`, `const trainedModel = await Model.load("churn_model.json");`, "console.log(trainedModel.featureNames);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "Create a model from an algorithm id, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("Model"),
      intro: "Use a model class (`new LogisticRegression({ C: 0.5 })`), or `new Model(algorithmId, params)` with the algorithm's id: both make the same model. Unknown parameters and invalid values throw `OptionError` at once. A model is also read from a configuration file with `Model.fromConfig`.",
      signature: "new Model(algorithmId: string, params?: Record<string, unknown>);",
      params: [req("algorithmId", "string", 'The algorithm\'s id, for example "logistic_regression"', MODEL_ID_VALUES), opt("params", "Record<string, unknown>", "{}", "The settings of the model, by name: they are on the page of its class")],
      properties: [
        prop("algorithmId", "string", "The algorithm's id"),
        prop("label", "string", "The algorithm's name"),
        prop("params", "Readonly<Record<string, unknown>>", "Every parameter in force, the defaults filled in"),
        prop("pausable", "boolean", "Its training can pause: the MLP trained in epochs (not L-BFGS, more than one epoch)"),
        method("train", "train(target, data, options?): TrainingRun", "Train the model", { href: docHref(`${MODEL}/train`) }),
        method("search", "search(target, data, options): SearchRun", "Search hyperparameters", { href: docHref(`${MODEL}/search`) }),
        method("preflight", "preflight(target, data, options?): Promise<PreflightReport>", "What would stop a training", { href: docHref(`${MODEL}/preflight`) }),
        method("saveConfig", "saveConfig(file: string): Promise<string>", "Write the model configuration file", { href: docHref(`${MODEL}/saveConfig`) }),
        method("toConfig", "toConfig(): Record<string, unknown>", "The configuration file's object", { href: docHref(`${MODEL}/toConfig`) }),
        staticMethod("fromJSON", "static fromJSON(value: unknown): Promise<TrainedModel>", "Read a trained model from memory", { href: docHref(`${MODEL}/fromJSON`) }),
        staticMethod("list", "static list(options?): AlgorithmInfo[]", "Every algorithm", { href: docHref(`${MODEL}/list`) }),
        staticMethod("fitting", "static fitting(answer, data): AlgorithmInfo[]", "The algorithms for a question on a dataset", { href: docHref(`${MODEL}/fitting`) }),
        staticMethod("fromConfig", "static fromConfig(file): Promise<Model>", "Read a model configuration file", { href: docHref(`${MODEL}/fromConfig`) }),
        staticMethod("load", "static load(file: string): Promise<TrainedModel>", "Read a trained model file", { href: docHref(`${MODEL}/load`) }),
        staticMethod("preflight", "static preflight(target, data, options): Promise<PreflightReport>", "The pre-flight, for a Model or an algorithm id", { href: docHref(`${MODEL}/preflightStatic`) }),
      ],
      example: [IMPORT("Model"), "", `const model = new Model("logistic_regression", { C: 0.5 });`, "console.log(model.label, model.params);"].join("\n"),
    })),
    view(MODEL, "train", "train", "Train the model and measure it", "method", {
      names: "LogisticRegression",
      intro: [
        `Starts the training at once, on a worker thread, and returns a \`TrainingRun\`: await it for the \`TrainingResult\`, listen to its progress, pause (the MLP), resume or cancel it. By default, 20 % of the rows are kept to measure the model; see [How a model is measured](${docHref("models/evaluation")}).`,
        "Every column except the target and the columns whose role is not `feature` is a feature, unless **features** says otherwise. A **script** is refitted inside every training part, so the evaluation stays unbiased. Problems that stop the training throw `OptionError`; a dataset that needs fixing throws `DatasetNeedsFixingError`.",
      ].join("\n\n"),
      signature: "train(target: string | number | null | undefined, data: string | Dataset, options?: TrainOptions & TrainLifecycleOptions): TrainingRun;",
      params: [TARGET, DATA, opt("options", "TrainOptions & TrainLifecycleOptions", "{}", "The evaluation, the features, the seed, a preprocessing script, checkpoints…", { children: [...TRAIN_OPTIONS, ...LIFECYCLE_OPTIONS] })],
      returns: returns("TrainingRun", `The training in progress: await it for the TrainingResult (see [TrainingRun](${docHref("models/TrainingRun")}))`),
      example: [IMPORT("LogisticRegression"), LOAD, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, "const model = new LogisticRegression({ C: 0.5 });", `const trainingRun = model.train("churned", trainingDataset, { features, protocol: { kind: "stratified_kfold", nFolds: 5 }, seed: 42 });`, `trainingRun.on("progress", (progress: { done: number; total: number }) => console.log(progress.done, progress.total));`, "const result = await trainingRun;", "console.log(result.summary);"].join("\n"),
    }),
    view(MODEL, "search", "search", "Search the best hyperparameters", "method", {
      names: "RandomForestClassifier",
      intro: "Trains one candidate per combination of the searched settings (grid) or per random draw (random), on this model's other settings, scores each with the evaluation protocol, and refits the best one with the full protocol. Returns a `SearchRun`: await it for the result.",
      signature: "search(target: string | number | null | undefined, data: string | Dataset, options: SearchOptions & TrainOptions): SearchRun;",
      params: [TARGET, DATA, req("options", "SearchOptions & TrainOptions", "The searched settings (required: **spaces**) and the training's options", { children: [...SEARCH_OPTIONS, ...TRAIN_OPTIONS] })],
      returns: returns("SearchRun", "The search in progress; awaited, a SearchResult", { children: SEARCH_RESULT }),
      example: [IMPORT("RandomForestClassifier"), LOAD, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, "const model = new RandomForestClassifier();", `const searchResult = await model.search("churned", trainingDataset, { features, spaces: { nEstimators: [100, 300], maxDepth: [4, 8, null] } });`, "console.log(searchResult.bestParams, searchResult.bestScore);", "const bestModel = searchResult.useBest();", "console.log(bestModel.params);"].join("\n"),
    }),
    view(MODEL, "preflight", "preflight", "What would stop this training, without running it", "method", {
      names: "LogisticRegression",
      intro: "Checks this training without running it: what stops the training, the dataset's problems, the memory estimate and the task. Nothing is trained.",
      signature: "preflight(target: string | number | null | undefined, data: string | Dataset, options?: TrainOptions): Promise<PreflightReport>;",
      params: [TARGET, DATA, opt("options", "TrainOptions", "{}", "The training's options", { children: TRAIN_OPTIONS })],
      returns: returns("Promise<PreflightReport>", "What the pre-flight found", { children: PREFLIGHT }),
      example: [IMPORT("LogisticRegression"), "", "const model = new LogisticRegression();", `const preflightReport = await model.preflight("churned", "customers.csv");`, "console.log(preflightReport.ok, preflightReport.blockers, preflightReport.datasetProblems);"].join("\n"),
    }),
    view(MODEL, "saveConfig", "saveConfig", "Write the model configuration file", "method", {
      names: "LogisticRegression",
      intro: "Writes a `spinoml-model-config` file: the algorithm and its settings, no data. `Model.fromConfig` reads it. `.json` is added to a name without an extension.",
      signature: "saveConfig(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT("LogisticRegression"), "", `const model = new LogisticRegression({ C: 2, penalty: "l1" });`, `const writtenPath = await model.saveConfig("logistic_config.json");`, "console.log(writtenPath);"].join("\n"),
    }),
    view(MODEL, "toConfig", "toConfig", "The configuration file's object", "method", {
      names: "LogisticRegression",
      intro: "Gives the object **saveConfig** writes, to store it without a file (in a database, for example). `Model.fromConfig` reads it.",
      signature: "toConfig(): Record<string, unknown>;",
      params: [],
      returns: returns("Record<string, unknown>", "The configuration"),
      example: [IMPORT("LogisticRegression, Model"), "", `const storedText = JSON.stringify(new LogisticRegression({ C: 2 }).toConfig());`, "const model = await Model.fromConfig(JSON.parse(storedText));", "console.log(model.params);"].join("\n"),
    }),
    view(MODEL, "list", "list", "Every algorithm", "static method", {
      names: "Model",
      intro: `The ${API.models.filter((m) => !m.baseline).length} algorithms, with the ${API.models.filter((m) => m.baseline).length} baselines when asked.`,
      signature: "static list(options?: { includeBaselines?: boolean }): AlgorithmInfo[];",
      params: [opt("options", "{ includeBaselines?: boolean }", "{}", "What is listed", { children: [opt("includeBaselines", "boolean", "false", "Add the dummy classifier and regressor")] })],
      returns: returns("AlgorithmInfo[]", "One entry per algorithm", { children: ALGORITHM_INFO }),
      example: [IMPORT("Model"), "", "const algorithms = Model.list({ includeBaselines: true });", "console.log(algorithms.map((algorithm) => algorithm.algorithmId));"].join("\n"),
    }),
    view(MODEL, "fitting", "fitting", 'The algorithms for "What do you want to predict?" on a dataset', "static method", {
      names: "Model",
      intro: 'The algorithms that fit what you want to predict, when the dataset has a column that fits it. Use it to offer a choice of models in your interface.',
      signature: 'static fitting(answer: "number" | "category" | "yesno" | "none", data: Dataset): AlgorithmInfo[];',
      params: [req("answer", '"number" | "category" | "yesno" | "none"', "What you want to predict", values({ '"number"': "A quantity: the regressors", '"category"': "A category: the classifiers", '"yesno"': "Yes or no: the classifiers", '"none"': "Nothing: the clustering and anomaly models" })), req("data", "Dataset", "The dataset")],
      returns: returns("AlgorithmInfo[]", "The algorithms that fit", { children: ALGORITHM_INFO }),
      example: [IMPORT("Model"), LOAD, "", `const dataset = await Dataset.load("customers.csv");`, `const algorithms = Model.fitting("yesno", dataset);`, "console.log(algorithms.map((algorithm) => algorithm.label));"].join("\n"),
    }),
    view(MODEL, "fromConfig", "fromConfig", "Read a model configuration file", "static method", {
      names: "Model",
      intro: `Reads a \`spinoml-model-config\` file (written by **saveConfig**): its algorithm and the settings in force. ${ZIP_NOTE}`,
      signature: "static fromConfig(file: string | Record<string, unknown>): Promise<Model>;",
      params: [req("file", "string | Record<string, unknown>", "The file's path, or its object")],
      returns: returns("Promise<Model>", "The model (not trained)"),
      example: [IMPORT("Model"), "", FEATURES, `const model = await Model.fromConfig("logistic_config.json");`, `const result = await model.train("churned", "customers.csv", { features });`, "console.log(result.summary);"].join("\n"),
    }),
    view(MODEL, "load", "load", "Read a trained model file", "static method", {
      names: "Model",
      intro: `Reads a model file (\`spinoml-model\`, written by \`TrainedModel.save\`). The file is never changed. Returns a [TrainedModel](${docHref("models/TrainedModel")}). ${ZIP_NOTE}`,
      signature: "static load(file: string): Promise<TrainedModel>;",
      params: [req("file", "string", "The model file's path")],
      returns: returns("Promise<TrainedModel>", "The trained model"),
      example: [IMPORT("Model"), "", `const trainedModel = await Model.load("churn_model.json");`, `const predictions = await trainedModel.predict("new_customers.csv");`, "console.log(predictions.predictions);"].join("\n"),
    }),
    view(MODEL, "fromJSON", "fromJSON", "Read a trained model from memory", "static method", {
      names: "Model",
      intro: `Reads a trained model kept outside a file, such as in a database or object storage. Returns a [TrainedModel](${docHref("models/TrainedModel")}). See [Store models and datasets](${docHref("integrate/storage")}).`,
      signature: "static fromJSON(value: unknown): Promise<TrainedModel>;",
      params: [req("value", "unknown", "The object `trainedModel.toJSON()` gives, its JSON text, or the model file's bytes")],
      returns: returns("Promise<TrainedModel>", "The trained model"),
      example: [IMPORT("LogisticRegression, Model"), "", FEATURES, `const result = await new LogisticRegression().train("churned", "customers.csv", { features });`, "const storedText = JSON.stringify(result.model.toJSON());", "const trainedModel = await Model.fromJSON(storedText);", "console.log(trainedModel.featureNames);"].join("\n"),
    }),
    view(MODEL, "preflightStatic", "preflight (static)", "The pre-flight, for a Model or an algorithm id", "static method", {
      names: "Model",
      intro: "The same as the **preflight** method, with the model given in `options.model`.",
      signature: "static preflight(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions & { model: Model | string }): Promise<PreflightReport>;",
      params: [TARGET, DATA, req("options", "TrainOptions & { model: Model | string }", "The model (required) and the training's options", { children: [req("model", "Model | string", "A Model, or an algorithm id"), ...TRAIN_OPTIONS] })],
      returns: returns("Promise<PreflightReport>", "What the pre-flight found", { children: PREFLIGHT }),
      example: [IMPORT("Model"), "", `const preflightReport = await Model.preflight("churned", "customers.csv", { model: "gradient_boosting_classifier" });`, "console.log(preflightReport.ok, preflightReport.blockers);"].join("\n"),
    }),
  ],
);

// ── Runs ──────────────────────────────────────────────────────────────────

export const RUN_STATE_VALUES = values({
  '"queued"': "It waits for a free worker thread",
  '"running"': "It runs",
  '"pausing"': "It will pause at its next checkpoint",
  '"paused"': "It is paused: **resume** continues it",
  '"completed"': "It is finished, and its result is ready",
  '"cancelled"': "It was stopped",
  '"failed"': "It ended with an error",
});
export const CHECKPOINT_INFO: ApiItem[] = [
  field("path", "string | null", "The file written; null when there is none"),
  field("epoch", "number", "The epochs done"),
  field("epochs", "number", "The epochs asked for"),
  field("fit", "number", "Which training of the model it is, from 0: a cross-validation has several"),
  field("finishedFits", "number", "The trainings of the model already finished"),
  field("savedAt", "string", "When (ISO 8601)"),
];
export const EVENTS: ApiItem[] = [
  { name: "progress", kind: "event", type: "TrainingProgress", summary: "The training moved forward", children: TRAINING_PROGRESS },
  { name: "epoch", kind: "event", type: "object", summary: "The neural network finished an epoch", children: [field("epoch", "number", "The epoch finished, from 1"), field("epochs", "number | null", "The epochs asked for"), field("loss", "number", "Its loss"), field("history", "number[]", "The losses since the start")] },
  { name: "log", kind: "event", type: "string", summary: "A message about the settings, the preparation or the training" },
  { name: "checkpoint", kind: "event", type: "TrainingCheckpointInfo", summary: "A checkpoint was reached", children: CHECKPOINT_INFO },
  { name: "paused", kind: "event", type: "TrainingCheckpointInfo", summary: "The training is paused at this checkpoint", children: CHECKPOINT_INFO },
  { name: "resumed", kind: "event", type: "object", summary: "The training continues", children: [field("epoch", "number", "The epoch it continues from"), field("epochs", "number", "The epochs asked for")] },
];
const EVENT_VALUES = values(Object.fromEntries(EVENTS.map((e) => [`"${e.name}"`, e.summary])));

const RUN = "models/TrainingRun";
const runView = (id: string, summary: string, body: { intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; example: string }) => view(RUN, id, id, summary, "method", { names: "MLP", ...body });
const MLP_START = [IMPORT("MLP"), LOAD, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, `const model = new MLP({ optimizer: "adam", epochs: 300 });`, `const trainingRun = model.train("churned", trainingDataset, { features, checkpoint: { everyEpochs: 50, directory: "checkpoints" } });`];

const trainingRunNode = section(
  "TrainingRun",
  "TrainingRun",
  "A training in progress: await it, follow it, pause, resume or cancel it",
  () => ({
    kind: "overview",
    importCode: IMPORT("TrainingRun"),
    intro: [
      "A `TrainingRun` is what `model.train(...)` returns: the training runs on a worker thread while your code goes on. `await trainingRun` gives the `TrainingResult` (or throws the training's error, `CancelledError` after a cancel).",
      "**on** follows its events (progress, epochs, messages, checkpoints). A training that can pause (the MLP trained in epochs: see **pausable**) can **pause** at its next checkpoint, write a checkpoint file, and **resume** on the same trajectory; any training can **cancel**.",
    ].join("\n\n"),
    example: [...MLP_START, `trainingRun.on("epoch", (epochInfo: { epoch: number; loss: number }) => console.log(epochInfo.epoch, epochInfo.loss));`, "const result = await trainingRun;", "console.log(result.history);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a TrainingRun, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("TrainingRun"),
      intro: "A TrainingRun has no public constructor: `model.train(...)` returns it. The type is exported for your annotations.",
      properties: [
        prop("state", "RunState", "Where it stands", RUN_STATE_VALUES),
        prop("warnings", "string[]", "The messages known so far (training configuration, preprocessing; the engine's at the end)"),
        prop("checkpoint", "TrainingCheckpointInfo | null", "The last checkpoint (null before the first)", { children: CHECKPOINT_INFO }),
        prop("pausable", "boolean", "This training can pause and write checkpoints"),
        method("on", "on(event: string, callback): this", "Follow an event", { href: docHref(`${RUN}/on`), children: EVENTS }),
        method("pause", "pause(): Promise<TrainingCheckpointInfo | null>", "Pause at the next checkpoint", { href: docHref(`${RUN}/pause`) }),
        method("resume", "resume(): Promise<void>", "Continue a paused training", { href: docHref(`${RUN}/resume`) }),
        method("cancel", "cancel(options?: { force?: boolean }): Promise<void>", "Stop the training", { href: docHref(`${RUN}/cancel`) }),
        method("checkpointJSON", "checkpointJSON(): Record<string, unknown> | null", "The last checkpoint's object, to store it yourself", { href: docHref(`${RUN}/checkpointJSON`) }),
        method("[Symbol.asyncIterator]", "for await (const progress of trainingRun)", "The progress, until the training ends", { href: docHref(`${RUN}/iterate`) }),
        method("then / catch / finally", "then(onResult?, onError?)", "A TrainingRun is awaitable: `await trainingRun` gives the TrainingResult", { href: docHref(`${RUN}/then`) }),
      ],
      example: [...MLP_START, "console.log(trainingRun.state, trainingRun.pausable);"].join("\n"),
    })),
    runView("on", "Follow an event of the training", {
      intro: "Calls **callback** each time the event happens. Returns the run, so calls can be chained.",
      signature: "on<K extends keyof TrainingEvents>(event: K, callback: (value: TrainingEvents[K]) => void): this;",
      params: [req("event", '"progress" | "epoch" | "log" | "checkpoint" | "paused" | "resumed"', "The event", { ...EVENT_VALUES, children: EVENTS }), req("callback", "(value) => void", "The function to call, with the value of the event (above)")],
      returns: returns("this", "The same run (for chaining)"),
      example: [...MLP_START, `trainingRun.on("log", (message: string) => console.log(message)).on("checkpoint", (checkpointInfo: { path: string | null }) => console.log(checkpointInfo.path));`, "await trainingRun;"].join("\n"),
    }),
    runView("pause", "Pause at the next checkpoint", {
      intro: "Asks the training to stop at its next checkpoint (an epoch boundary). With `checkpoint.directory`, the checkpoint is written as a file, which `train(..., { resumeFrom })` can continue later, even in another process. Only a pausable training can pause: otherwise `UnsupportedOperationError`.",
      signature: "pause(): Promise<TrainingCheckpointInfo | null>;",
      params: [],
      returns: returns("Promise<TrainingCheckpointInfo | null>", "The checkpoint it paused at, or null when the training ended first", { children: CHECKPOINT_INFO }),
      example: [...MLP_START, "const checkpointInfo = await trainingRun.pause();", "console.log(checkpointInfo?.path);", "await trainingRun.resume();", "const result = await trainingRun;", "console.log(result.summary);"].join("\n"),
    }),
    runView("resume", "Continue a paused training", {
      intro: "Continues from the checkpoint it paused at: the result is the one the training would have had without the pause.",
      signature: "resume(): Promise<void>;",
      params: [],
      returns: returns("Promise<void>", "Resolves when the training is running again"),
      example: [...MLP_START, "await trainingRun.pause();", "await trainingRun.resume();", "const result = await trainingRun;", "console.log(result.summary);"].join("\n"),
    }),
    runView("cancel", "Stop the training", {
      intro: "Cooperative by default: the engine stops at its next check. **force** stops the worker thread at once (a new one replaces it). The run then rejects with `CancelledError`. A paused training is discarded (its checkpoint files stay).",
      signature: "cancel(options?: { force?: boolean }): Promise<void>;",
      params: [opt("options", "{ force?: boolean }", "{}", "How it stops", { children: [opt("force", "boolean", "false", "How fast it stops", values({ true: "At once: the worker thread is stopped, and another one replaces it", false: "At the next check of the engine, usually within a moment" }))] })],
      returns: returns("Promise<void>", "Resolves when it has stopped"),
      example: [IMPORT("RandomForestClassifier"), `import { CancelledError } from "spinoml";`, LOAD, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, `const trainingRun = new RandomForestClassifier().train("churned", trainingDataset, { features });`, "await trainingRun.cancel();", "try {", "  await trainingRun;", "} catch (trainingError) {", "  console.log(trainingError instanceof CancelledError);", "}"].join("\n"),
    }),
    runView("checkpointJSON", "The last checkpoint's object, to store it yourself", {
      intro: "Gives the last checkpoint as an object (null before the first one). Keep it anywhere, and give it to **resumeFrom** to continue the training later, in this process or another.",
      signature: "checkpointJSON(): Record<string, unknown> | null;",
      params: [],
      returns: returns("Record<string, unknown> | null", "The checkpoint file's object"),
      example: [...MLP_START, "await trainingRun.pause();", "const storedText = JSON.stringify(trainingRun.checkpointJSON());", "console.log(storedText.length);", "await trainingRun.cancel();"].join("\n"),
    }),
    view(RUN, "iterate", "for await", "Follow the progress in a loop", "method", {
      names: "RandomForestClassifier",
      intro: "A TrainingRun can be read in a `for await` loop: each turn gives the training's progress, and the loop ends with the training. It throws if the training fails or is cancelled. Await the run afterwards for its result.",
      signature: "for await (const progress of trainingRun) { … }",
      params: [],
      returns: returns("TrainingProgress", "The progress, at each turn", { children: TRAINING_PROGRESS }),
      example: [IMPORT("RandomForestClassifier"), "", FEATURES, `const trainingRun = new RandomForestClassifier().train("churned", "customers.csv", { features });`, "for await (const progress of trainingRun) console.log(progress.stage, progress.done, progress.total);", "const result = await trainingRun;", "console.log(result.summary);"].join("\n"),
    }),
    view(RUN, "then", "then / catch / finally", "Await the run for its result", "method", {
      names: "LogisticRegression",
      intro: "A TrainingRun is awaitable (it implements `then`, `catch` and `finally` as a Promise does): `await trainingRun` gives the `TrainingResult`, or throws the training's error.",
      signature: "then<A, B>(onResult?: (result: TrainingResult) => A, onError?: (error: unknown) => B): Promise<A | B>;",
      params: [opt("onResult", "(result: TrainingResult) => A | PromiseLike<A>", undefined, "Called with the result"), opt("onError", "(error: unknown) => B | PromiseLike<B>", undefined, "Called with the error")],
      returns: returns("Promise<A | B>", "As a Promise's then"),
      example: [IMPORT("LogisticRegression"), "", FEATURES, `const result = await new LogisticRegression().train("churned", "customers.csv", { features });`, "console.log(result.summary);"].join("\n"),
    }),
  ],
);

const SEARCH = "models/SearchRun";
const searchRunNode = section(
  "SearchRun",
  "SearchRun",
  "A hyperparameter search in progress: await it for the SearchResult",
  () => ({
    kind: "overview",
    importCode: IMPORT("SearchRun"),
    intro: "A `SearchRun` is what `model.search(...)` returns. `await searchRun` gives the search's result (every candidate, the best settings, the best candidate refitted, and **useBest**). It reports its progress with **on** and stops with **cancel**.",
    example: [IMPORT("RandomForestClassifier"), "", FEATURES, `const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5, 9, 15] } });`, `searchRun.on("progress", (progress: unknown) => console.log(progress));`, "const searchResult = await searchRun;", "console.log(searchResult.bestParams);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a SearchRun, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("SearchRun"),
      intro: "A SearchRun has no public constructor: `model.search(...)` returns it. Awaited, it gives the SearchResult below.",
      properties: [
        prop("state", "RunState", "Where it stands", RUN_STATE_VALUES),
        method("on", 'on("progress", callback): this', "Follow the search's progress", { href: docHref(`${SEARCH}/on`) }),
        method("cancel", "cancel(options?: { force?: boolean }): Promise<void>", "Stop the search", { href: docHref(`${SEARCH}/cancel`) }),
        method("[Symbol.asyncIterator]", "for await (const progress of searchRun)", "The progress, until the search ends: as for a TrainingRun", { href: docHref(`${RUN}/iterate`) }),
        method("then / catch / finally", "then(onResult?, onError?)", "A SearchRun is awaitable: `await searchRun` gives the SearchResult", { href: docHref(`${RUN}/then`) }),
        prop("(awaited)", "SearchResult", "What `await searchRun` gives", { children: SEARCH_RESULT }),
      ],
      example: [IMPORT("RandomForestClassifier"), "", FEATURES, `const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5] } });`, "console.log(searchRun.state);", "const searchResult = await searchRun;", "console.log(searchResult.trials.length);"].join("\n"),
    })),
    view(SEARCH, "on", "on", "Follow the search's progress", "method", {
      names: "RandomForestClassifier",
      intro: "Calls **callback** with the search's progress (the candidates done so far). Returns the run.",
      signature: 'on(event: "progress", callback: (value: TrainingProgress) => void): this;',
      params: [req("event", '"progress"', "The event", values({ '"progress"': "A candidate is finished. The only event of a search" })), req("callback", "(progress: TrainingProgress) => void", "Called with the progress", { children: TRAINING_PROGRESS })],
      returns: returns("this", "The same run"),
      example: [IMPORT("RandomForestClassifier"), "", FEATURES, `const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5, 9] } });`, `searchRun.on("progress", (progress: unknown) => console.log(progress));`, "await searchRun;"].join("\n"),
    }),
    view(SEARCH, "cancel", "cancel", "Stop the search", "method", {
      names: "RandomForestClassifier",
      intro: "Stops the search (cooperative, or at once with **force**); the run rejects with `CancelledError`.",
      signature: "cancel(options?: { force?: boolean }): Promise<void>;",
      params: [opt("options", "{ force?: boolean }", "{}", "How it stops", { children: [opt("force", "boolean", "false", "How fast it stops", values({ true: "At once: the worker thread is stopped, and another one replaces it", false: "At the next check of the engine, usually within a moment" }))] })],
      returns: returns("Promise<void>", "Resolves when it has stopped"),
      example: [IMPORT("RandomForestClassifier"), "", FEATURES, `const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5, 9] } });`, "await searchRun.cancel({ force: true });", "console.log(searchRun.state);"].join("\n"),
    }),
  ],
);

// ── TrainingResult ────────────────────────────────────────────────────────

const RESULT = "models/TrainingResult";
const SAVED_AS: Record<string, string> = { saveOutputs: "churn_outputs.json", saveMetrics: "churn_metrics.json", saveReport: "churn_report.html", savePredictionsCsv: "churn_predictions.csv", saveTrainingConfig: "churn_training_config.json" };
const START = [IMPORT("LogisticRegression"), "", FEATURES, `const result = await new LogisticRegression().train("churned", "customers.csv", { features });`];
const PREDICTED: ApiItem[] = [
  field("yTrue", "number[]", "The true values. For classes, their position in **labels**"),
  field("predictions", "number[]", "The predictions, written the same way"),
  field("proba", "number[][] | null", "Classification: the probability of each class, for each row"),
  field("decision", "number[] | null", "The decision scores, for the models that have them"),
];
export const OUTPUT_SET: ApiItem[] = [field("name", "string", "The part: `test`, `validation` or `train`"), field("rowIndexes", "number[]", "Its rows in the data, from 0"), ...PREDICTED];
export const EVAL_SET: ApiItem[] = [
  ...OUTPUT_SET,
  field("scores", "number[] | null", "Isolation forest: the anomaly scores"),
  field("metrics", "Record<string, unknown>", "Its metrics, by id: a number, or null when it can't be computed"),
  field("baselineMetrics", "Record<string, unknown>", "The metrics of a model that learns nothing"),
];
export const SPLIT: ApiItem[] = [
  field("repeat", "number", "Which repeat of the cross-validation, from 0"),
  field("fold", "number", "Which part of the cross-validation, from 0"),
  field("nTrain", "number", "The training rows"),
  field("trainMetrics", "Record<string, unknown>", "The metrics on the training rows, by id"),
  field("evals", "EvalSetView[]", "Each part measured", { children: EVAL_SET }),
  field("converged", "boolean | null", "Whether the model converged; null for a model that does not iterate"),
  field("nIter", "number | null", "Its iterations"),
  field("warnings", "string[]", "Its warnings"),
  field("fitMs", "number", "Its time in milliseconds"),
];
export const UPLOADED_SET: ApiItem[] = [
  field("name", "string", "The part: `test`, `validation` or `train`"),
  field("rowIds", "string[]", "The identifiers of its rows"),
  field("rowIndexes", "Array<number | null> | null", "Its rows in **data**, from 0; null without **data**"),
  ...PREDICTED,
];
const saveView = (id: string, summary: string, intro: string, formats?: ApiItem) =>
  view(RESULT, id, id, summary, "method", {
    names: "LogisticRegression",
    intro,
    signature: `${id}(file: string${formats ? `, options?: ${formats.type}` : ""}): Promise<string>;`,
    params: [req("file", "string", "The path to write"), ...(formats ? [formats] : [])],
    returns: returns("Promise<string>", "The path written"),
    example: [...START, `const writtenPath = await result.${id}("${SAVED_AS[id]}");`, "console.log(writtenPath);"].join("\n"),
  });

/** The files of a training without a file: name, type, what it is. */
const RESULT_TEXTS: Array<[string, string, string]> = [
  ["toJSON", "TrainingResultJson", "The result as plain JSON, without the model (NaN and infinite numbers become null)"],
  ["toHtml", "Promise<string>", "The report as an HTML page: what **saveReport** writes"],
  ["toMarkdown", "Promise<string>", "The report in Markdown: what **saveReport** writes in a .md file"],
  ["toMetricsJson", "string", "The metrics file's JSON text: what **saveMetrics** writes"],
  ["toMetricsCsv", "string", "The metrics as a CSV text: what **saveMetrics** writes in a .csv file"],
  ["toOutputsJson", "string", "The outputs file's text: what **saveOutputs** writes"],
  ["toPredictionsCsv", "string", "The held-out predictions as a CSV text: what **savePredictionsCsv** writes"],
  ["toTrainingConfig", "Record<string, unknown>", "The training configuration's object: give it as **config** to train the same way again. The settings of the model are not in it (see `model.toConfig`)"],
];
const RESULT_PROPERTIES: ApiItem[] = [
  prop("model", "TrainedModel", `The trained model (see [TrainedModel](${docHref("models/TrainedModel")}))`),
  prop("algorithmId", "string", "The algorithm"),
  prop("task", "string", "The task", TASK_VALUES),
  prop("target", "string | null", "The target column"),
  prop("features", "string[]", "The feature columns"),
  prop("labels", "string[] | null", "Classification: the class labels (yTrue and predictions hold their indexes)"),
  prop("protocol", "Record<string, unknown>", "How the model was measured: the options of **protocol** in `train`", { children: PROTOCOL.map(({ required: _r, default: _d, ...x }) => ({ ...x, kind: "field" as const })) }),
  prop("summary", "Record<string, Record<string, MetricSummary>>", "The metrics of each part, by the name of the part and the id of the metric: `result.summary.test.accuracy.mean`", { detail: `The parts: \`test\`, \`validation\` (when there is one) and \`train\`. [Metrics](${docHref("models/metrics")}) gives the ids.`, children: METRIC_SUMMARY }),
  prop("baselineSummary", "Record<string, Record<string, MetricSummary>>", "The same for a model that learns nothing", { children: METRIC_SUMMARY }),
  prop("splits", "object[]", "Each training of the model: one, or one for each part of a cross-validation", { children: SPLIT }),
  prop("outputs", "TrainingOutputSet[]", "The predictions on the rows the model has not seen, for each part", { children: OUTPUT_SET }),
  prop("history", "object | null", "The loss of each epoch of a neural network; null for the others", { children: [field("loss", "number[]", "One value for each epoch")] }),
  prop("converged", "boolean | null", "Whether the final fit converged"),
  prop("nTrainRows", "number", "Rows of the final fit"),
  prop("introspection", "object | null", "What the model learned: coefficients, importances, centres…", { detail: "Its fields depend on the model: they are on the page of its class, under “What it learns”. null for a `DummyRegressor` or a `DummyClassifier`." }),
  prop("diagnostics", "object | null", "For a clustering: the silhouette of each row; null for the others", {
    children: [field("rowIds", "string[]", "The identifiers of the rows"), field("silhouette", "object | undefined", "How well each row fits in its cluster", { children: [field("labels", "number[]", "The cluster of each row"), field("values", "number[]", "Its silhouette, −1 to 1: near 1, it is well inside; below 0, another cluster is closer")] })],
  }),
  prop("trainingProfile", "object | null", "What is kept of the training data to recognise unusual rows", {
    children: [
      field("featureNames", "string[]", "The columns the model reads"),
      field("min, max, mean", "number[]", "The range and the mean of each"),
      field("nRows", "number", "The number of rows"),
      field("chol", "number[]", "The Cholesky factor of their covariance, row by row: it gives the Mahalanobis distance"),
      field("ridge", "number", "What was added to the covariance to keep it stable"),
      field("referenceD2", "number[]", "The squared distances of the training rows, in order (2,001 at most)"),
    ],
  }),
  prop("permutationImportance", "object | null", "How much the score drops when a column is shuffled; null when it was not asked", {
    children: [
      field("evalSet", "string", "The part it was measured on"),
      field("scoring", "string", "The score used"),
      field("nRepeats", "number", "How many times each column was shuffled"),
      field("features", "string[]", "The columns"),
      field("mean", "number[]", "For each column, the mean drop of the score. Near 0: the model does not need it"),
      field("stdAcrossSplits", "number[] | null", "Its standard deviation over the trainings; null with a single one"),
      field("perSplit", "object[]", "The detail of each training", { children: [field("repeat, fold", "number", "Which one"), field("baseline", "number", "The score before any shuffle"), field("mean, std", "number[]", "The drop for each column")] }),
    ],
  }),
  prop("warnings", "string[]", "The engine's warnings"),
  prop("explorationFit", "boolean", "The training data was made by steps that learned from all its rows"),
  prop("preprocessing", "object", "The preparation kept in the model", { children: [field("steps", "number", "The number of steps"), field("unknownReason", "string | null", "Why it can't be kept, for example steps that ran before a join: new rows must then go through the same steps, with the values learned on the training data")] }),
];
/** Those that **toJSON** gives. */
const RESULT_JSON: ApiItem[] = RESULT_PROPERTIES.filter((x) => !["model", "trainingProfile"].includes(x.name)).map((x) => ({ ...x, kind: "field" as const }));
const resultNode = section(
  "TrainingResult",
  "TrainingResult",
  "A finished training: metrics, splits, outputs, the trained model, and its files",
  () => ({
    kind: "overview",
    importCode: IMPORT("TrainingResult"),
    intro: [
      "A `TrainingResult` is a finished training: the metrics of every evaluated set (**summary**, **splits**), the baselines' metrics, the held-out predictions (**outputs**), the loss history, diagnostics and warnings, and the trained model (**model**, a `TrainedModel`).",
      `Its save methods write its files: the outputs (which the model charts read), the metrics, the report, the predictions and the training configuration. \`TrainingResult.fromFiles\` reads them back. Each file is also available without a file, as text or as an object: see [toJSON and the other formats](${docHref("models/TrainingResult/toJSON")}).`,
    ].join("\n\n"),
    example: [...START, "console.log(result.task, result.summary);", `await result.saveReport("churn_report.html");`, `await result.model.save("churn_model.json");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a TrainingResult, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("TrainingResult"),
      intro: "A TrainingResult is what awaiting `model.train(...)` gives (its constructor is used by `train`, not by you). From files, use `TrainingResult.fromFiles`.",
      properties: [
        ...RESULT_PROPERTIES,
        staticMethod("fromFiles", "static fromFiles(files): Promise<TrainingFiles>", "Read a training back from its files", { href: docHref(`${RESULT}/fromFiles`) }),
        method("saveOutputs", "saveOutputs(file: string): Promise<string>", "Write the held-out predictions", { href: docHref(`${RESULT}/saveOutputs`) }),
        method("saveMetrics", "saveMetrics(file, options?): Promise<string>", "Write the metrics", { href: docHref(`${RESULT}/saveMetrics`) }),
        method("saveReport", "saveReport(file, options?): Promise<string>", "Write the report", { href: docHref(`${RESULT}/saveReport`) }),
        method("savePredictionsCsv", "savePredictionsCsv(file: string): Promise<string>", "Write the predictions as CSV", { href: docHref(`${RESULT}/savePredictionsCsv`) }),
        method("toDataset", "toDataset(): Promise<Dataset>", "The data with the predictions as new columns", { href: docHref(`${RESULT}/toDataset`) }),
        ...RESULT_TEXTS.map(([name, type, summary]) => method(name, `${name}(): ${type}`, summary, { href: docHref(`${RESULT}/toJSON`) })),
        method("saveTrainingConfig", "saveTrainingConfig(file: string): Promise<string>", "Write the training configuration", { href: docHref(`${RESULT}/saveTrainingConfig`) }),
      ],
      example: [...START, "console.log(result.features, result.labels, result.splits.length);"].join("\n"),
    })),
    view(RESULT, "fromFiles", "fromFiles", "Read a training back from its files", "static method", {
      names: "TrainingResult",
      intro: "Reads the files a training wrote (metrics, outputs, model): the summaries, the splits' metrics, the warnings, the outputs and the model. What only a training in this process has (introspection, diagnostics, history) is null.",
      signature: "static fromFiles(files: TrainingFilesInput): Promise<TrainingFiles>;",
      params: [
        req("files", "TrainingFilesInput", "The files (at least one)", { children: [opt("metrics", "string | object", undefined, "A metrics report (`spinoml-metrics-report`): its path, object or bytes"), opt("outputs", "string | object", undefined, "A model outputs file (`spinoml-model-outputs`): its path, object or bytes"), opt("model", "string | object", undefined, "The model file (`spinoml-model`): its path, object or bytes"), opt("data", "Dataset", undefined, "The training data, to give the outputs' rows their 0-based indexes")] }),
      ],
      returns: returns("Promise<TrainingFiles>", "The training as the files hold it", {
        children: [
          field("algorithmId", "string", "The algorithm"),
          field("task", "string | null", "The task", TASK_VALUES), field("target", "string | null", "The target"), field("labels", "string[] | null", "The classes"), field("protocol", "Record<string, unknown> | null", "How the model was measured"),
          field("summary, baselineSummary", "Record<string, Record<string, MetricSummary>> | null", "The metrics of each part", { children: METRIC_SUMMARY }), field("splits", "object[]", "Each training of the model: **repeat**, **fold**, **nTrain**, **trainMetrics**, **evals**, **converged**, **nIter** and **warnings**"),
          field("outputs", "UploadedOutputSet[] | null", "The predictions of each part", { children: UPLOADED_SET }),
          field("model", "TrainedModel | null", "The model"),
          field("datasetFingerprint", "string | null", "The training data's fingerprint"),
          { name: "saveOutputs", kind: "method", signature: "saveOutputs(file: string): Promise<string>", summary: "Write the outputs file again" },
          { name: "saveMetrics", kind: "method", signature: 'saveMetrics(file: string, options?: { format?: "json" | "csv" }): Promise<string>', summary: "Write the metrics again (JSON or CSV)" },
        ],
      }),
      example: [IMPORT("TrainingResult"), "", `const trainingFiles = await TrainingResult.fromFiles({ metrics: "churn_metrics.json", outputs: "churn_outputs.json", model: "churn_model.json" });`, "console.log(trainingFiles.summary, trainingFiles.model?.featureNames);"].join("\n"),
    }),
    saveView("saveOutputs", "Write the held-out predictions", "Writes the held-out predictions (`spinoml-model-outputs`): `Chart.create` reads it (**outputsFile**)."),
    saveView("saveMetrics", "Write the metrics", "Writes the metrics: JSON (`spinoml-metrics-report`, the default) or CSV (from `format`, else the file's extension).", opt("options", '{ format?: "json" | "csv" }', "{}", "The format", { children: [opt("format", '"json" | "csv"', "from the extension, else json", "The format of the file", values({ '"json"': "`TrainingResult.fromFiles` reads it", '"csv"': "For a spreadsheet" }))] })),
    saveView("saveReport", "Write the report", "Writes the training report: HTML (the default) or Markdown (from `format`, else the extension).", opt("options", '{ format?: "html" | "md" }', "{}", "The format", { children: [opt("format", '"html" | "md"', "from the extension, else html", "The format of the file", values({ '"html"': "A page, with charts", '"md"': "A text, in Markdown" }))] })),
    saveView("savePredictionsCsv", "Write the predictions as CSV", "Writes the held-out predictions as CSV (out-of-fold for a cross-validation)."),
    view(RESULT, "toDataset", "toDataset", "The data with the predictions as new columns", "method", {
      names: "LogisticRegression",
      intro: "Gives a new `Dataset`. With a target, it holds the held-out rows only (never rows the model learned from), with `predicted_<target>` and one probability column per class. Without a target, it holds every row, with its `cluster`, or its `anomaly` label and `anomaly_score`. The column `prediction_set` says where each row comes from. The new columns have the role `\"exclude\"`, so no model takes them as features.",
      signature: "toDataset(): Promise<Dataset>;",
      params: [],
      returns: returns("Promise<Dataset>", "The rows with their predictions"),
      example: [...START, "const scoredDataset = await result.toDataset();", `await scoredDataset.toCsv("churn_scored.csv");`].join("\n"),
    }),
    view(RESULT, "toJSON", "toJSON and the other formats", "The result as JSON, text or an object, without a file", "method", {
      names: "LogisticRegression",
      intro: "**toJSON** gives the metrics, splits, outputs, history and diagnostics as plain JSON, to store them or send them to a page. It does not hold the model: that is `result.model.toJSON()`.\n\nThe other methods below give what the save methods write, as text or as an object, so an application can answer a request or fill a database without writing a file.",
      signature: RESULT_TEXTS.map(([name, type]) => `${name}(): ${type};`).join("\n"),
      params: [],
      returns: returns("TrainingResultJson", "The fields of the result, as plain JSON", { children: [field("formatVersion", "string", "The version of this description"), ...RESULT_JSON] }),
      blocks: [{ id: "others", title: "The other formats", items: RESULT_TEXTS.slice(1).map(([name, type, summary]) => method(name, `${name}(): ${type}`, summary)) }],
      example: [...START, "const resultJson = result.toJSON();", "console.log(resultJson.summary, resultJson.features);", "const reportPage = await result.toHtml();", "console.log(reportPage.length, result.toMetricsCsv());"].join("\n"),
    }),
    saveView("saveTrainingConfig", "Write the training configuration", "Writes a `spinoml-training-config` file: `train(..., { config })` applies it. It holds the target, the features, the roles, the script, the measure and the seed, with the columns by name. The settings of the model are written by `model.saveConfig`."),
  ],
);

// ── TrainedModel ──────────────────────────────────────────────────────────

const TRAINED = "models/TrainedModel";
const LOADED = [IMPORT("Model"), "", `const trainedModel = await Model.load("churn_model.json");`];
const trainedNode = section(
  "TrainedModel",
  "TrainedModel",
  "A trained model: predict, save, export",
  () => ({
    kind: "overview",
    importCode: IMPORT("TrainedModel"),
    intro: [
      "A `TrainedModel` is a trained model: `result.model` after a training, `Model.load(file)`, or `Model.fromJSON(value)` from a database. It **predict**s new rows. When it holds the preprocessing that made its training data, new rows go through it first, with the values the steps learned.",
      "**inputSchema** and **toJsonSchema** say what a row must hold, to check a request or build a form. **warmUp** makes the first prediction as fast as the next ones.",
      "**save** writes the model file and **toJSON** gives its object.",
    ].join("\n\n"),
    example: [...LOADED, `const newCustomersPredictions = await trainedModel.predict("new_customers.csv");`, "console.log(newCustomersPredictions.predictions, newCustomersPredictions.metrics);", `await newCustomersPredictions.saveCsv("new_customers_predictions.csv");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a TrainedModel, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("TrainedModel"),
      intro: "Use `result.model` (after `await model.train(...)`), `Model.load(file)` or `Model.fromJSON(value)`: the constructor reads a model file's object and is meant for them.",
      properties: [
        prop("algorithmId", "string", "The algorithm"),
        prop("params", "Record<string, unknown>", "The model file's parameters"),
        prop("task", "string | null", "The task", TASK_VALUES),
        prop("target", "string | null", "The target column"),
        prop("featureNames", "string[]", "The features, in order"),
        prop("labels", "string[] | null", "Classification: the class labels"),
        prop("embeddedPreprocessing", "boolean", "The model file carries the preprocessing that made its training data (applied to raw new data)"),
        prop("modelIdentity", "ModelIdentity", "The file's identity", { children: MODEL_IDENTITY }),
        method("predict", "predict(data, rowSelection?, options?): Promise<ModelOutput>", "Predict new rows", { href: docHref(`${TRAINED}/predict`) }),
        method("inputSchema", "inputSchema(): Promise<ModelInputSchema>", "The columns a row must hold", { href: docHref(`${TRAINED}/inputSchema`) }),
        method("toJsonSchema", "toJsonSchema(): Promise<Record<string, unknown>>", "The same as a standard JSON Schema", { href: docHref(`${TRAINED}/toJsonSchema`) }),
        method("warmUp", "warmUp(): Promise<void>", "Make the first prediction as fast as the next ones", { href: docHref(`${TRAINED}/warmUp`) }),
        method("save", "save(file: string): Promise<string>", "Write the model file", { href: docHref(`${TRAINED}/save`) }),
        method("toJSON", "toJSON(): Record<string, unknown>", "The model file's object", { href: docHref(`${TRAINED}/toJSON`) }),
      ],
      example: [...LOADED, "console.log(trainedModel.algorithmId, trainedModel.featureNames, trainedModel.modelIdentity);"].join("\n"),
    })),
    view(TRAINED, "predict", "predict", "Predict new rows", "method", {
      names: "Model",
      intro: [
        "Predicts one row or many. Give plain objects as they come from JSON, a `Dataset`, or the path of a CSV file. A file is read as the training file was: the same marks for numbers, dates and missing values. Give new rows as they are, never prepared: the preparation is saved in the model, which applies it before the prediction, with the values it learned.",
        "When the rows hold the target, the metrics are computed too. Rows that lack a column the model reads, whose types do not match, or whose numbers are in another unit, throw `SchemaMismatchError`. Rows that went through a script of their own throw `PreprocessingStateError`. What is worth checking is in **warnings**.",
        `See [Give new data as they are](${docHref("models/predictions", "what-to-give")}) for what to give in each case, [How predictions work](${docHref("models/predictions")}) for the checks, the preprocessing and the unusual rows, and [Predict from JSON rows](${docHref("integrate/json-rows")}) for an application.`,
      ].join("\n\n"),
      signature: "predict(data: Row | readonly Row[] | string | Dataset, options?: PredictOptions): Promise<ModelOutput>;\npredict(data: Row | readonly Row[] | string | Dataset, rowSelection: RowSelection, options?: PredictOptions): Promise<ModelOutput>;",
      params: [req("data", "Row | readonly Row[] | string | Dataset", "The rows: one object, an array of objects, a Dataset, or a file's path", { detail: `${ROWS_DETAIL} The columns are those of **inputSchema**; other keys are ignored.` }), ROW_SELECTION, opt("options", "PredictOptions", "{}", "The threshold, the seed, the data's state", { children: PREDICT_OPTIONS })],
      returns: returns("Promise<ModelOutput>", "The predictions, probabilities, metrics and where they come from", { children: MODEL_OUTPUT }),
      example: [...LOADED, `const onePrediction = await trainedModel.predict({ age: 42, visits: 12, purchases: 3 });`, "console.log(onePrediction.predictions[0], onePrediction.proba);", `const filePredictions = await trainedModel.predict("new_customers.csv", { start: 0, stop: 100 }, { threshold: 0.4 });`, "console.log(filePredictions.predictions);"].join("\n"),
    }),
    view(TRAINED, "inputSchema", "inputSchema", "The columns a row must hold", "method", {
      names: "Model",
      intro: "Describes the columns a prediction needs, as they are before the model's preprocessing: types, whether a value may be missing, the categories and the ranges seen in training. Use it to build a form.",
      signature: "inputSchema(): Promise<ModelInputSchema>;",
      params: [],
      returns: returns("Promise<ModelInputSchema>", "The description", { children: INPUT_SCHEMA }),
      example: [...LOADED, "const inputSchema = await trainedModel.inputSchema();", "for (const column of inputSchema.columns) console.log(column.name, column.type, column.nullable, column.categories);"].join("\n"),
    }),
    view(TRAINED, "toJsonSchema", "toJsonSchema", "What a row must hold, as a standard JSON Schema", "method", {
      names: "Model",
      intro: `Gives one row's description as a JSON Schema (draft 2020-12), which validators and form libraries read. Other keys are allowed: **predict** ignores them. See [Validate the input](${docHref("integrate/validation")}).`,
      signature: "toJsonSchema(): Promise<Record<string, unknown>>;",
      params: [],
      returns: returns("Promise<Record<string, unknown>>", "The JSON Schema of one row"),
      example: [...LOADED, "const rowSchema = await trainedModel.toJsonSchema();", "console.log(JSON.stringify(rowSchema, null, 2));"].join("\n"),
    }),
    view(TRAINED, "warmUp", "warmUp", "Make the first prediction as fast as the next ones", "method", {
      names: "Model",
      intro: "Starts the worker threads and sends them the model. Call it once when a server starts, before it accepts requests.",
      signature: "warmUp(): Promise<void>;",
      params: [],
      returns: returns("Promise<void>", "Resolves when every worker thread is ready"),
      example: [...LOADED, "await trainedModel.warmUp();", "console.log(\"ready\");"].join("\n"),
    }),
    view(TRAINED, "save", "save", "Write the model file", "method", {
      names: "LogisticRegression",
      intro: "Writes the `spinoml-model` file, which `Model.load` reads. `.json` is added to a name without an extension.",
      signature: "save(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [...START, `const writtenPath = await result.model.save("churn_model.json");`, "console.log(writtenPath);"].join("\n"),
    }),
    view(TRAINED, "toJSON", "toJSON", "The model file's object", "method", {
      names: "Model",
      intro: "The object **save** writes (and `JSON.stringify(trainedModel)` gives): store it anywhere, and read it back with `Model.fromJSON`.",
      signature: "toJSON(): Record<string, unknown>;",
      params: [],
      returns: returns("Record<string, unknown>", "The model file's object"),
      example: [...LOADED, "const modelFileObject = trainedModel.toJSON();", "console.log(Object.keys(modelFileObject));"].join("\n"),
    }),
  ],
);

const TEST = (extra: ApiItem[]): ApiItem[] => [field("statistic", "number", "The value of the test"), field("pValue", "number", "The p-value: a small one means that chance alone would rarely give such a difference"), ...extra];
export const PAIR: ApiItem[] = [
  field("a", "string", "The first model: its file's name if it has one, and its algorithm's id"),
  field("b", "string", "The second model"),
  field("comparison", "object", "The tests for classes, and what was compared", {
    children: [
      field("comparable", "boolean", "Whether the two models can be compared"),
      field("reason", "string | undefined", "Why they can't be"),
      field("metric", "string", "The metric compared"),
      field("higherIsBetter", "boolean", "Whether a larger value is better"),
      field("evalSet", "string", "The rows used"),
      field("differences", "object[]", "What differs between the two models", { children: [field("field", "string", "The setting"), field("a, b", "string", "Its value in each model")] }),
      field("mcnemar", "object | null", "Classes: McNemar's test on the right and wrong answers", { children: TEST([field("exact", "boolean", "The exact test (few rows)"), field("aRightBWrong, aWrongBRight", "number", "The rows where only one of the two is right"), field("rows", "number", "The rows compared")]) }),
      field("delong", "object | null", "Two classes, with probabilities: DeLong's test on the ROC AUC", { children: [field("aucA, aucB", "number", "The two areas"), field("z, pValue, se", "number", "The statistic, its p-value, and the standard error of the difference"), field("rows", "number", "The rows compared")] }),
      field("folds", "object | null", "The scores of each part of a cross-validation. Always null here: the models are compared on the same rows", { children: [field("a, b", "number[]", "The scores of each model")] }),
      field("pairedT", "object | null", "The t-test on these scores: always null here", { children: TEST([field("df", "number", "The degrees of freedom"), field("meanDifference", "number", "The mean difference")]) }),
      field("correctedT", "object | null", "The corrected t-test on these scores: always null here", { children: TEST([field("df", "number", "The degrees of freedom"), field("meanDifference", "number", "The mean difference"), field("testTrainRatio", "number", "The test rows divided by the training rows")]) }),
      field("wilcoxon", "object | null", "The Wilcoxon test on these scores: always null here", { children: TEST([field("exact", "boolean", "The exact test (few values)")]) }),
      field("notes", "string[]", "What to know"),
    ],
  }),
  field("errorTests", "object | null", "Regression: the tests on the absolute errors, row by row", {
    children: [
      field("rows", "number", "The rows compared"),
      field("pairedT", "object | null", "The paired t-test", { children: TEST([field("df", "number", "Its degrees of freedom"), field("meanDifference", "number", "The error of the first model minus that of the second: below 0, the first is closer")]) }),
      field("wilcoxon", "object | null", "The Wilcoxon signed-rank test", { children: TEST([field("exact", "boolean", "The exact test (few rows)")]) }),
    ],
  }),
];
export const RANKING: ApiItem[] = [
  field("metrics", "object[]", "Each metric that can rank models", {
    children: [
      field("id", "string", "The metric's id"),
      field("label", "string", "Its name, to show"),
      field("direction", "string", "Which values are better", DIRECTION_VALUES),
      field("standings", "object[]", "The models, the best first", { children: [field("model", "string", "The model"), field("value", "number | null", "Its value"), field("rank", "number | null", "Its rank: 1 is the best, and equal values share a rank"), field("place", "string | null", "Its rank as a text, to show")] }),
    ],
  }),
];

// ── PredictionRun ─────────────────────────────────────────────────────────

const PRUN = "models/PredictionRun";
const predictionRunNode = section(
  "PredictionRun",
  "PredictionRun",
  "Several models' predictions on the same rows, and their comparison",
  () => ({
    kind: "overview",
    importCode: IMPORT("PredictionRun"),
    intro: "A `PredictionRun` holds the predictions of several models: their outputs on the same rows, their metrics and the comparison between them, saved as a `spinoml-prediction-run` file. Make one from `predictMany`'s outputs with `PredictionRun.of`, or read one with `PredictionRun.load`.",
    example: [IMPORT("Model, PredictionRun, predictMany"), "", `const firstModel = await Model.load("logistic_model.json");`, `const secondModel = await Model.load("forest_model.json");`, `const modelOutputs = await predictMany([firstModel, secondModel], "test.csv");`, "const predictionRun = await PredictionRun.of(modelOutputs);", `await predictionRun.save("churn_prediction_run.json");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a PredictionRun, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("PredictionRun"),
      intro: "A PredictionRun has no public constructor: use `PredictionRun.of`, `PredictionRun.load` or `PredictionRun.fromJSON`.",
      properties: [
        prop("dataset", "object", "The data that were predicted", { children: [field("name", "string", "Its name"), field("fingerprint", "string", "Its fingerprint")] }),
        prop("createdAt", "string", "When (ISO 8601)"),
        prop("outputs", "object[]", "The predictions of each model", {
          children: [field("model", "string", "The name of the model in the run"), field("rowIds", "string[]", "The identifiers of the rows"), field("predictions", "Array<number | string | boolean>", "Its predictions"), field("proba", "number[][] | null", "The probability of each class"), field("classLabels", "string[] | null", "The classes"), field("metrics", "unknown", "Its metrics, when the rows hold the true values")],
        }),
        prop("comparison", "unknown[]", "The comparison of each pair of models: the fields of **pairs** in `compareModels`", { children: PAIR }),
        staticMethod("of", "static of(outputs: readonly ModelOutput[]): Promise<PredictionRun>", "The run of predictMany's outputs", { href: docHref(`${PRUN}/of`) }),
        staticMethod("load", "static load(file: string): Promise<PredictionRun>", "Read a prediction run file", { href: docHref(`${PRUN}/load`) }),
        staticMethod("fromJSON", "static fromJSON(value: unknown): Promise<PredictionRun>", "Read a prediction run from memory", { href: docHref(`${PRUN}/fromJSON`) }),
        method("models", "models(): Promise<TrainedModel[]>", "The run's models", { href: docHref(`${PRUN}/models`) }),
        method("save", "save(file: string): Promise<string>", "Write the prediction run file", { href: docHref(`${PRUN}/save`) }),
        method("toJSON", "toJSON(): PredictionRunFile", "The file's object", { href: docHref(`${PRUN}/toJSON`) }),
      ],
      example: [IMPORT("PredictionRun"), "", `const predictionRun = await PredictionRun.load("churn_prediction_run.json");`, "console.log(predictionRun.dataset, predictionRun.outputs.map((output) => output.model));"].join("\n"),
    })),
    view(PRUN, "of", "of", "The run of predictMany's outputs, with their comparison", "static method", {
      names: "Model, PredictionRun, predictMany",
      intro: "Builds the run from outputs of the same data (`predictMany`'s), and compares the models.",
      signature: "static of(outputs: readonly ModelOutput[]): Promise<PredictionRun>;",
      params: [req("outputs", "readonly ModelOutput[]", "The models' outputs on the same data")],
      returns: returns("Promise<PredictionRun>", "The run"),
      example: [IMPORT("Model, PredictionRun, predictMany"), "", `const trainedModels = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];`, `const modelOutputs = await predictMany(trainedModels, "test.csv");`, "const predictionRun = await PredictionRun.of(modelOutputs);", "console.log(predictionRun.comparison);"].join("\n"),
    }),
    view(PRUN, "load", "load", "Read a prediction run file", "static method", {
      names: "PredictionRun",
      intro: `Reads a \`spinoml-prediction-run\` file (written by **save**). ${ZIP_NOTE}`,
      signature: "static load(file: string): Promise<PredictionRun>;",
      params: [req("file", "string", "The file's path")],
      returns: returns("Promise<PredictionRun>", "The run"),
      example: [IMPORT("PredictionRun"), "", `const predictionRun = await PredictionRun.load("churn_prediction_run.json");`, "console.log(predictionRun.createdAt);"].join("\n"),
    }),
    view(PRUN, "fromJSON", "fromJSON", "Read a prediction run from memory", "static method", {
      names: "PredictionRun",
      intro: "Reads a prediction run kept outside a file, such as in a database.",
      signature: "static fromJSON(value: unknown): Promise<PredictionRun>;",
      params: [req("value", "unknown", "The object **toJSON** gives, its JSON text, or the file's bytes")],
      returns: returns("Promise<PredictionRun>", "The run"),
      example: [IMPORT("PredictionRun"), "", `const savedRun = await PredictionRun.load("churn_prediction_run.json");`, "const storedText = JSON.stringify(savedRun.toJSON());", "const predictionRun = await PredictionRun.fromJSON(storedText);", "console.log(predictionRun.createdAt);"].join("\n"),
    }),
    view(PRUN, "models", "models", "The run's models", "method", {
      names: "PredictionRun",
      intro: "The models stored in the run.",
      signature: "models(): Promise<TrainedModel[]>;",
      params: [],
      returns: returns("Promise<TrainedModel[]>", "The trained models"),
      example: [IMPORT("PredictionRun"), "", `const predictionRun = await PredictionRun.load("churn_prediction_run.json");`, "const trainedModels = await predictionRun.models();", "console.log(trainedModels.map((trainedModel) => trainedModel.algorithmId));"].join("\n"),
    }),
    view(PRUN, "save", "save", "Write the prediction run file", "method", {
      names: "PredictionRun",
      intro: "Writes the `spinoml-prediction-run` file, which `PredictionRun.load` reads. `.json` is added to a name without an extension.",
      signature: "save(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT("PredictionRun"), "", `const predictionRun = await PredictionRun.load("churn_prediction_run.json");`, `const writtenPath = await predictionRun.save("churn_prediction_run_copy.json");`, "console.log(writtenPath);"].join("\n"),
    }),
    view(PRUN, "toJSON", "toJSON", "The prediction run file's object", "method", {
      names: "PredictionRun",
      intro: "The object **save** writes.",
      signature: "toJSON(): PredictionRunFile;",
      params: [],
      returns: returns("PredictionRunFile", "The file's object"),
      example: [IMPORT("PredictionRun"), "", `const predictionRun = await PredictionRun.load("churn_prediction_run.json");`, "console.log(JSON.stringify(predictionRun.toJSON()).length);"].join("\n"),
    }),
  ],
);

// ── Functions ─────────────────────────────────────────────────────────────

const functions: DocNode[] = [
  leaf("MODEL_CLASSES", "MODEL_CLASSES", "Every model class, by algorithm id", () => ({
    kind: "instantiate",
    importCode: IMPORT("MODEL_CLASSES"),
    intro: "`MODEL_CLASSES` is an object (not a function): each algorithm id gives its model class, to create a model from an id known only at run time. `new MODEL_CLASSES.logistic_regression()` is `new LogisticRegression()`.",
    properties: [prop("[algorithmId]", "new (params?) => Model", 'A model class, for each id of `Model.list({ includeBaselines: true })` (for example `logistic_regression`, `random_forest_classifier`, `kmeans`)')],
    example: [IMPORT("MODEL_CLASSES"), "", "const algorithmIds = Object.keys(MODEL_CLASSES);", "const modelClass = MODEL_CLASSES.kmeans!;", "const model = new modelClass();", "console.log(algorithmIds.length, model.algorithmId);"].join("\n"),
  })),
  view("models", "describeModel", "describeModel", "A model and its settings, described as plain JSON", "function", {
    names: "describeModel",
    intro: "Gives what a model does and every setting with its type, default, limits, choices and help text: build a settings form in your own interface from it.",
    signature: "function describeModel(model: string): ModelInfo;",
    params: [req("model", "string", "The id of the algorithm, or the name of its class: `\"random_forest_classifier\"` or `\"RandomForestClassifier\"`", MODEL_ID_VALUES)],
    returns: returns("ModelInfo", "The description", {
      children: [
        field("algorithmId", "string", "Its id", MODEL_ID_VALUES), field("label", "string", "Its name, to show"), field("family", "string", "What it does", FAMILY_VALUES),
        field("summary", "string", "What it does"),
        field("reference, notes", "string | null", "What it was tested against, and what to know"),
        field("needsTarget", "boolean", "Whether it needs a column to predict"), field("baseline", "boolean", "Whether it is a baseline"), field("scaleSensitive", "boolean", "Whether its columns should be on similar scales"),
        field("parameters", "ParameterInfo[]", "Its settings", { children: PARAMETER_INFO }),
      ],
    }),
    example: [IMPORT("describeModel"), "", `const modelInfo = describeModel("random_forest_classifier");`, "for (const parameter of modelInfo.parameters) console.log(parameter.label, parameter.type, parameter.default);"].join("\n"),
  }),
  view("models", "listMetrics", "listMetrics", "The metrics, with their formulas", "function", {
    names: "listMetrics",
    intro: "Gives every metric, or those of one task, with its formula, its range and which values are better.",
    signature: "function listMetrics(task?: MetricTask): MetricInfo[];",
    params: [opt("task", '"regression" | "binary" | "multiclass" | "clustering" | "anomaly"', undefined, "Only the metrics of this task. Without it: every metric", TASK_VALUES)],
    returns: returns("MetricInfo[]", "The metrics", {
      children: [field("metricId", "string", "Its id, as in `result.summary`"), field("label", "string", "Its name, to show"), field("meaning", "string", "How to read it, in one sentence"), field("formula, range, reference", "string", "Its formula, its range and the library function it was tested against"), field("note", "string | null", "What to know"), field("tasks", "MetricTask[]", "The tasks it applies to", TASK_VALUES), field("direction", '"higher" | "lower" | "none"', "Which values are better", DIRECTION_VALUES)],
    }),
    example: [IMPORT("listMetrics"), "", `const regressionMetrics = listMetrics("regression");`, "console.log(regressionMetrics.map((metric) => [metric.label, metric.formula]));"].join("\n"),
  }),
  view("models", "predictMany", "predictMany", "Several models on the same rows, in parallel", "function", {
    names: "Model, predictMany",
    intro: "Predicts the same rows with several models, one job per model on the worker threads: the outputs are each `trainedModel.predict(...)`'s.",
    signature: "function predictMany(models: readonly TrainedModel[], data: Row | readonly Row[] | string | Dataset, rowSelection?: RowSelection, options?: PredictOptions): Promise<ModelOutput[]>;",
    params: [req("models", "readonly TrainedModel[]", "The models"), req("data", "Row | readonly Row[] | string | Dataset", "The rows: one object, an array of objects, a Dataset, or a file's path", { detail: ROWS_DETAIL }), ROW_SELECTION, opt("options", "PredictOptions", "{}", "As **predict**'s", { children: PREDICT_OPTIONS })],
    returns: returns("Promise<ModelOutput[]>", "One output per model, in the order of **models**", { children: MODEL_OUTPUT }),
    example: [IMPORT("Model, predictMany"), "", `const trainedModels = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];`, `const modelOutputs = await predictMany(trainedModels, "test.csv");`, "console.log(modelOutputs.map((modelOutput) => modelOutput.metrics.values));"].join("\n"),
  }),
  view("models", "compareModels", "compareModels", "Compare several models' predictions", "function", {
    names: "Model, compareModels, predictMany",
    intro: "Compares the models of `predictMany`'s outputs: a statistical test for every pair of models, and the standings per metric.",
    signature: "function compareModels(outputs: readonly ModelOutput[]): Promise<ModelComparison>;",
    params: [req("outputs", "readonly ModelOutput[]", "Outputs of the same rows (with the true values)")],
    returns: returns("Promise<ModelComparison>", "The comparison", {
      children: [field("formatVersion", "string", "The version of this description"), field("pairs", "PredictionPair[]", "Every pair of models, with the tests that apply to them", { children: PAIR }), field("ranking", "RankingView | null", "The models in order, for each metric; null without true values", { children: RANKING })],
    }),
    example: [IMPORT("Model, compareModels, predictMany"), "", `const trainedModels = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];`, `const modelOutputs = await predictMany(trainedModels, "test.csv");`, "const comparison = await compareModels(modelOutputs);", "console.log(comparison.ranking);"].join("\n"),
  }),
];

export const modelsModule: DocNode = section(
  "models",
  "spinoml/models",
  "The model classes, training, search, trained models and predictions",
  () => ({
    kind: "overview",
    importCode: `import * as models from "spinoml/models";`,
    intro: [
      "`spinoml/models` trains models, measures them, and predicts.",
      `- \`Model\` and the ${API.models.length} model classes (\`LinearRegression\`, \`LogisticRegression\`, \`RandomForestClassifier\`, \`KMeans\`, \`MLP\`…): create a model, then **train** or **search** it.\n- \`TrainingRun\` and \`SearchRun\`: a training or search in progress.\n- \`TrainingResult\`: a finished training, its metrics and files.\n- \`TrainedModel\`: a trained model; it predicts and saves.\n- \`PredictionRun\`, \`predictMany\` and \`compareModels\`: several models on the same rows.`,
      `Three pages explain the ideas: [How a model is measured](${docHref("models/evaluation")}), [How predictions work](${docHref("models/predictions")}) and [Metrics](${docHref("models/metrics")}).`,
      "Everything here is also exported by `spinoml`.",
    ].join("\n\n"),
    example: [`import * as models from "spinoml/models";`, `import { Dataset } from "spinoml/data";`, "", `const trainingDataset = await Dataset.load("customers.csv");`, FEATURES, "const model = new models.GradientBoostingClassifier();", `const result = await model.train("churned", trainingDataset, { features });`, `const predictions = await result.model.predict("new_customers.csv");`, "console.log(predictions.predictions);"].join("\n"),
  }),
  [
    textPage("evaluation", "How a model is measured", "Ways to measure a model, the results of a training, pause and resume", "models-evaluation"),
    textPage("predictions", "How predictions work", "The checks, the preprocessing, unusual rows, and comparing models", "models-predictions"),
    textPage("metrics", "Metrics", "Every metric, with its formula, its range and the library function it matches", "models-metrics"),
    modelNode, ...modelClassNodes(), trainingRunNode, searchRunNode, resultNode, trainedNode, predictionRunNode, ...functions,
  ],
);
