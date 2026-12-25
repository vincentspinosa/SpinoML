/** The NodeJS Documentation's `spinoml/models` module (SDK Implementation, Step 14, B). */
import { docHref, nodeDocHref } from "../../ui/pages/docs/reference";
import { modelClassNodes } from "./generated";
import { ZIP_NOTE, LIFECYCLE_OPTIONS, MODEL_OUTPUT, PREDICT_OPTIONS, ROW_SELECTION, TRAIN_OPTIONS } from "./shared";
import { field, leaf, method, opt, prop, req, returns, section, staticMethod, type ApiItem, type DocNode, type PageKind } from "./model";

const IMPORT = (names: string) => `import { ${names} } from "spinoml/models";`;
const LOAD = `import { Dataset } from "spinoml/data";`;

const view = (base: string, id: string, title: string, summary: string, kind: PageKind, body: { names: string; intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; example: string }): DocNode =>
  leaf(id, title, summary, () => ({ kind, importCode: IMPORT(body.names), intro: body.intro, signature: body.signature, params: body.params ?? [], returns: body.returns, example: body.example }));

const TARGET = req("target", "string | number | null | undefined", "The column to predict", { detail: "A column name or 0-based index. `null`: no target (the unsupervised algorithms: clustering, anomaly detection, PCA). `undefined`: the training configuration's target, else the dataset's target role." });
const DATA = req("data", "string | Dataset", "The training data: a Dataset, or a file's path");

const ALGORITHM_INFO: ApiItem[] = [
  field("algorithm_id", "string", 'Its id, for example "logistic_regression"'),
  field("label", "string", "Its name"),
  field("family", "string", "classification, regression, clustering, anomaly or decomposition"),
  field("needs_target", "boolean", "It needs a target"),
  field("baseline", "boolean", "It is a baseline (a dummy model)"),
  field("predicts_new_data", "boolean", "It can predict rows it was not trained on"),
];

const PREFLIGHT: ApiItem[] = [
  field("ok", "boolean", "true when nothing stops the training"),
  field("blockers", "Blocker[]", "What stops it (No-Code's red lines)"),
  field("dataset_problems", "Array<{ id: string; text: string }>", "The dataset problems Train shows (target, missing values, scales, imbalance, size)"),
  field("memory", "{ size: string; warning: string | null }", "The memory estimate and its warning"),
  field("task", '"regression" | "classification" | "unsupervised" | null', "The task the training would run"),
];

const SEARCH_OPTIONS: ApiItem[] = [
  req("spaces", "Record<string, unknown>", "The searched settings, by parameter name", { detail: 'Each value is a list of values (`[0.1, 1, 10]`), a range `{ kind: "uniform" | "log_uniform" | "int_uniform", low, high }`, `{ kind: "list", values }`, or a training configuration\'s entry `{ on, dim }` (searched when `on`).' }),
  opt("strategy", '"grid" | "random"', '"grid"', "Every combination, or random candidates"),
  opt("iterations", "number", "10", "The candidates of a random search"),
  opt("metric", "string", '"auto"', "The metric to optimise", { detail: '`"auto"`: the task\'s main metric. Otherwise a metric id, such as `"accuracy"`, `"roc_auc"` or `"r2"`.' }),
];

const SEARCH_RESULT: ApiItem[] = [
  field("algorithm_id", "string", "The algorithm"),
  field("strategy", '"grid" | "random"', "The strategy"),
  field("metric", "string", "The metric optimised"),
  field("higher_is_better", "boolean", "The metric's direction"),
  field("eval_set", "string", "The evaluated set the scores come from"),
  field("trials", "SearchTrialView[]", "Every candidate", { children: [field("index", "number", "Its index"), field("params", "Record<string, unknown>", "Its searched settings"), field("score", "number | null", "Its score"), field("std", "number | null", "The score's standard deviation across folds"), field("error", "string | null", "Why it failed"), field("ms", "number", "Its time in milliseconds")] }),
  field("best_index", "number | null", "The best candidate's index"),
  field("tied_best", "number[]", "Candidates tied with the best"),
  field("best_params", "Record<string, unknown> | null", "The best settings"),
  field("best_score", "number | null", "The best score"),
  field("best", "TrainingResult | null", "The best candidate refitted with the full protocol (null when every candidate failed)"),
  { name: "useBest", kind: "method", signature: "useBest(): Model", summary: "The model with the best settings (this model's other settings kept)" },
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
      "**Model** is the class every model class extends (`LogisticRegression`, `RandomForestClassifier`, `KMeans`…): its methods are documented once, here. A Model is an algorithm and its parameters, not trained yet.",
      "- **train** runs a training as No-Code's Train a Model does (the same evaluation protocol, metrics and baselines) and returns a `TrainingRun`; awaiting it gives a `TrainingResult`.\n- **search** runs a hyperparameter search.\n- **preflight** says what would stop a training, without running it.\n- **saveConfig** and **Model.fromConfig** write and read a model configuration file (Create Model › Download).\n- **Model.load** reads a trained model file (`TrainedModel`); **Model.list** and **Model.fitting** list the algorithms.",
      `The same in the No-Code version: [Create Model](${docHref("models")}) and [Train Model](${docHref("train")}).`,
    ].join("\n\n"),
    example: [IMPORT("Model, RandomForestClassifier"), LOAD, "", `const training_dataset = await Dataset.load("customers.csv");`, "const model = new RandomForestClassifier({ n_estimators: 200 });", `const result = await model.train("churned", training_dataset);`, "console.log(result.summary);", `await result.model.save("churn_model.json");`, `const trained_model = await Model.load("churn_model.json");`, "console.log(trained_model.feature_names);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "Create a model from an algorithm id, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("Model"),
      intro: "Use a model class (`new LogisticRegression({ c: 0.5 })`), or `new Model(algorithm_id, params)` with the algorithm's id: both make the same model. Unknown parameters and invalid values throw `OptionError` at once. A model is also read from a configuration file with **Model.fromConfig**.",
      signature: "new Model(algorithm_id: string, params?: Record<string, unknown>);",
      params: [req("algorithm_id", "string", 'The algorithm\'s id, for example "logistic_regression"', { detail: "`Model.list({ include_baselines: true })` gives every id; each model class's page names its own." }), opt("params", "Record<string, unknown>", "{}", "The parameters, in snake_case (omitted: the No-Code defaults)")],
      properties: [
        prop("algorithm_id", "string", "The algorithm's id"),
        prop("label", "string", "The algorithm's name"),
        prop("params", "Readonly<Record<string, unknown>>", "Every parameter in force, the defaults filled in (snake_case)"),
        prop("pausable", "boolean", "Its training can pause: the MLP trained in epochs (not L-BFGS, more than one epoch)"),
        method("train", "train(target, data, options?): TrainingRun", "Train the model", { href: nodeDocHref(`${MODEL}/train`) }),
        method("search", "search(target, data, options): SearchRun", "Search hyperparameters", { href: nodeDocHref(`${MODEL}/search`) }),
        method("preflight", "preflight(target, data, options?): Promise<PreflightReport>", "What would stop a training", { href: nodeDocHref(`${MODEL}/preflight`) }),
        method("saveConfig", "saveConfig(file: string): Promise<string>", "Write the model configuration file", { href: nodeDocHref(`${MODEL}/saveConfig`) }),
        staticMethod("list", "static list(options?): AlgorithmInfo[]", "Every algorithm", { href: nodeDocHref(`${MODEL}/list`) }),
        staticMethod("fitting", "static fitting(answer, data): AlgorithmInfo[]", "The algorithms for a question on a dataset", { href: nodeDocHref(`${MODEL}/fitting`) }),
        staticMethod("fromConfig", "static fromConfig(file): Promise<Model>", "Read a model configuration file", { href: nodeDocHref(`${MODEL}/fromConfig`) }),
        staticMethod("load", "static load(file: string): Promise<TrainedModel>", "Read a trained model file", { href: nodeDocHref(`${MODEL}/load`) }),
        staticMethod("preflight", "static preflight(target, data, options): Promise<PreflightReport>", "The pre-flight, for a Model or an algorithm id", { href: nodeDocHref(`${MODEL}/preflightStatic`) }),
      ],
      example: [IMPORT("Model"), "", `const model = new Model("logistic_regression", { c: 0.5 });`, "console.log(model.label, model.params);"].join("\n"),
    })),
    view(MODEL, "train", "train", "Train the model as No-Code's Train a Model does", "method", {
      names: "LogisticRegression",
      intro: [
        "Starts the training at once, on a worker thread, and returns a `TrainingRun`: await it for the `TrainingResult`, listen to its progress, pause (the MLP), resume or cancel it. The training is No-Code's: the same split or cross-validation, metrics, baselines and model file.",
        "Every column except the target and the columns whose role is not `feature` is a feature, unless **features** says otherwise. A `script` is refitted inside every training part, so the evaluation stays unbiased. Problems that stop the training (No-Code's red lines) throw `OptionError`; a dataset that needs fixing throws `DatasetNeedsFixingError`.",
      ].join("\n\n"),
      signature: "train(target: string | number | null | undefined, data: string | Dataset, options?: TrainOptions & TrainLifecycleOptions): TrainingRun;",
      params: [TARGET, DATA, opt("options", "TrainOptions & TrainLifecycleOptions", "{}", "The evaluation, the features, the seed, a preprocessing script, checkpoints…", { children: [...TRAIN_OPTIONS, ...LIFECYCLE_OPTIONS] })],
      returns: returns("TrainingRun", `The training in progress: await it for the TrainingResult (see [TrainingRun](${nodeDocHref("models/TrainingRun")}))`),
      example: [IMPORT("LogisticRegression"), LOAD, "", `const training_dataset = await Dataset.load("customers.csv");`, "const model = new LogisticRegression({ c: 0.5 });", `const training_run = model.train("churned", training_dataset, { protocol: { kind: "stratified_kfold", n_folds: 5 }, seed: 42 });`, `training_run.on("progress", (progress: { done: number; total: number }) => console.log(progress.done, progress.total));`, "const result = await training_run;", "console.log(result.summary);"].join("\n"),
    }),
    view(MODEL, "search", "search", "Search the best hyperparameters (Train › Hyperparameter search)", "method", {
      names: "RandomForestClassifier",
      intro: "Trains one candidate per combination of the searched settings (grid) or per random draw (random), on this model's other settings, scores each with the evaluation protocol, and refits the best one with the full protocol. Returns a `SearchRun`: await it for the result.",
      signature: "search(target: string | number | null | undefined, data: string | Dataset, options: SearchOptions & TrainOptions): SearchRun;",
      params: [TARGET, DATA, req("options", "SearchOptions & TrainOptions", "The searched settings (required: **spaces**) and the training's options", { children: [...SEARCH_OPTIONS, ...TRAIN_OPTIONS] })],
      returns: returns("SearchRun", "The search in progress; awaited, a SearchResult", { children: SEARCH_RESULT }),
      example: [IMPORT("RandomForestClassifier"), LOAD, "", `const training_dataset = await Dataset.load("customers.csv");`, "const model = new RandomForestClassifier();", `const search_result = await model.search("churned", training_dataset, { spaces: { n_estimators: [100, 300], max_depth: [4, 8, null] } });`, "console.log(search_result.best_params, search_result.best_score);", "const best_model = search_result.useBest();", "console.log(best_model.params);"].join("\n"),
    }),
    view(MODEL, "preflight", "preflight", "What would stop this training, without running it", "method", {
      names: "LogisticRegression",
      intro: "Runs Train's pre-flight for this model on this data: what stops the training, the dataset's problems, the memory estimate and the task. Nothing is trained.",
      signature: "preflight(target: string | number | null | undefined, data: string | Dataset, options?: TrainOptions): Promise<PreflightReport>;",
      params: [TARGET, DATA, opt("options", "TrainOptions", "{}", "The training's options", { children: TRAIN_OPTIONS })],
      returns: returns("Promise<PreflightReport>", "What the pre-flight found", { children: PREFLIGHT }),
      example: [IMPORT("LogisticRegression"), "", "const model = new LogisticRegression();", `const preflight_report = await model.preflight("churned", "customers.csv");`, "console.log(preflight_report.ok, preflight_report.blockers, preflight_report.dataset_problems);"].join("\n"),
    }),
    view(MODEL, "saveConfig", "saveConfig", "Write the model configuration file (Create Model › Download)", "method", {
      names: "SVC",
      intro: "Writes a `spinoml-model-config` file: the algorithm and its settings, no data. No-Code's Create Model and Train pages upload it, and **Model.fromConfig** reads it. `.json` is added to a name without an extension.",
      signature: "saveConfig(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT("SVC"), "", `const model = new SVC({ c: 2, kernel: "rbf" });`, `const written_path = await model.saveConfig("svc_config.json");`, "console.log(written_path);"].join("\n"),
    }),
    view(MODEL, "list", "list", "Every algorithm", "static method", {
      names: "Model",
      intro: "The 24 algorithms, with the 2 baselines when asked.",
      signature: "static list(options?: { include_baselines?: boolean }): AlgorithmInfo[];",
      params: [opt("options", "{ include_baselines?: boolean }", "{}", "What is listed", { children: [opt("include_baselines", "boolean", "false", "Add the dummy classifier and regressor")] })],
      returns: returns("AlgorithmInfo[]", "One entry per algorithm", { children: ALGORITHM_INFO }),
      example: [IMPORT("Model"), "", "const algorithms = Model.list({ include_baselines: true });", "console.log(algorithms.map((algorithm) => algorithm.algorithm_id));"].join("\n"),
    }),
    view(MODEL, "fitting", "fitting", 'The algorithms for "What do you want to predict?" on a dataset', "static method", {
      names: "Model",
      intro: 'No-Code\'s Train › "What do you want to predict?": the algorithms for an answer, when the dataset has a column that fits it.',
      signature: 'static fitting(answer: "number" | "category" | "yesno" | "none", data: Dataset): AlgorithmInfo[];',
      params: [req("answer", '"number" | "category" | "yesno" | "none"', 'What you want to predict: a number (regression), a category or yes / no (classification), or nothing (clustering, anomalies, PCA)'), req("data", "Dataset", "The dataset")],
      returns: returns("AlgorithmInfo[]", "The algorithms that fit", { children: ALGORITHM_INFO }),
      example: [IMPORT("Model"), LOAD, "", `const dataset = await Dataset.load("customers.csv");`, `const algorithms = Model.fitting("yesno", dataset);`, "console.log(algorithms.map((algorithm) => algorithm.label));"].join("\n"),
    }),
    view(MODEL, "fromConfig", "fromConfig", "Read a model configuration file", "static method", {
      names: "Model",
      intro: `Reads a \`spinoml-model-config\` file (Create Model › Download, or **saveConfig**): its algorithm and the settings in force. ${ZIP_NOTE}`,
      signature: "static fromConfig(file: string | Record<string, unknown>): Promise<Model>;",
      params: [req("file", "string | Record<string, unknown>", "The file's path, or its object")],
      returns: returns("Promise<Model>", "The model (not trained)"),
      example: [IMPORT("Model"), "", `const model = await Model.fromConfig("svc_config.json");`, `const result = await model.train("churned", "customers.csv");`, "console.log(result.summary);"].join("\n"),
    }),
    view(MODEL, "load", "load", "Read a trained model file", "static method", {
      names: "Model",
      intro: `Reads a model file (\`spinoml-model\` v1 or v2: No-Code's Download model JSON, or \`TrainedModel.save\`) as No-Code's Predict reads it. The file is never changed. Returns a [TrainedModel](${nodeDocHref("models/TrainedModel")}). ${ZIP_NOTE}`,
      signature: "static load(file: string): Promise<TrainedModel>;",
      params: [req("file", "string", "The model file's path")],
      returns: returns("Promise<TrainedModel>", "The trained model"),
      example: [IMPORT("Model"), "", `const trained_model = await Model.load("churn_model.json");`, `const predictions = await trained_model.predict("new_customers.csv");`, "console.log(predictions.predictions);"].join("\n"),
    }),
    view(MODEL, "preflightStatic", "preflight (static)", "The pre-flight, for a Model or an algorithm id", "static method", {
      names: "Model",
      intro: "The same as the **preflight** method, with the model given in `options.model`.",
      signature: "static preflight(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions & { model: Model | string }): Promise<PreflightReport>;",
      params: [TARGET, DATA, req("options", "TrainOptions & { model: Model | string }", "The model (required) and the training's options", { children: [req("model", "Model | string", "A Model, or an algorithm id"), ...TRAIN_OPTIONS] })],
      returns: returns("Promise<PreflightReport>", "What the pre-flight found", { children: PREFLIGHT }),
      example: [IMPORT("Model"), "", `const preflight_report = await Model.preflight("churned", "customers.csv", { model: "gradient_boosting_classifier" });`, "console.log(preflight_report.ok);"].join("\n"),
    }),
  ],
);

// ── Runs ──────────────────────────────────────────────────────────────────

const RUN_STATE = '`"queued"`, `"running"`, `"pausing"`, `"paused"`, `"completed"`, `"cancelled"` or `"failed"`';
const EVENTS: ApiItem[] = [
  { name: "progress", kind: "event", type: "TrainingProgress", summary: "The progress: `{ stage, done, total, label? }`" },
  { name: "epoch", kind: "event", type: "{ epoch, epochs, loss, history }", summary: "The MLP finished an epoch: its loss and the loss history" },
  { name: "log", kind: "event", type: "string", summary: "A message (training configuration, preprocessing, the engine's notes)" },
  { name: "checkpoint", kind: "event", type: "TrainingCheckpointInfo", summary: "A checkpoint was reached (see **checkpoint**)" },
  { name: "paused", kind: "event", type: "TrainingCheckpointInfo", summary: "The training paused at this checkpoint" },
  { name: "resumed", kind: "event", type: "{ epoch, epochs }", summary: "The training resumed" },
];
const CHECKPOINT_INFO: ApiItem[] = [
  field("path", "string | null", "The file written (null when none was)"),
  field("epoch", "number", "Epochs done of the fit in progress"),
  field("epochs", "number", "Epochs of that fit"),
  field("fit", "number", "Index of the fit in progress (folds of a cross-validation count up)"),
  field("finished_fits", "number", "Fits already finished"),
  field("saved_at", "string", "When (ISO 8601)"),
];

const RUN = "models/TrainingRun";
const runView = (id: string, summary: string, body: { intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; example: string }) => view(RUN, id, id, summary, "method", { names: "MLP", ...body });
const MLP_START = [IMPORT("MLP"), LOAD, "", `const training_dataset = await Dataset.load("customers.csv");`, `const model = new MLP({ optimizer: "adam", epochs: 300 });`, `const training_run = model.train("churned", training_dataset, { checkpoint: { every_epochs: 50, directory: "checkpoints" } });`];

const trainingRunNode = section(
  "TrainingRun",
  "TrainingRun",
  "A training in progress: await it, follow it, pause, resume or cancel it",
  () => ({
    kind: "overview",
    importCode: IMPORT("TrainingRun"),
    intro: [
      "A **TrainingRun** is what `model.train(...)` returns: the training runs on a worker thread while your code goes on. `await training_run` gives the `TrainingResult` (or throws the training's error, `CancelledError` after a cancel).",
      "**on** follows its events (progress, epochs, messages, checkpoints). A training that can pause (the MLP trained in epochs: see **pausable**) can **pause** at its next checkpoint, write a checkpoint file, and **resume** on the same trajectory; any training can **cancel**.",
    ].join("\n\n"),
    example: [...MLP_START, `training_run.on("epoch", (epoch_info: { epoch: number; loss: number }) => console.log(epoch_info.epoch, epoch_info.loss));`, "const result = await training_run;", "console.log(result.history);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a TrainingRun, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("TrainingRun"),
      intro: "A TrainingRun has no public constructor: `model.train(...)` returns it. The type is exported for your annotations.",
      properties: [
        prop("state", "RunState", `Where it stands: ${RUN_STATE}`),
        prop("warnings", "string[]", "The messages known so far (training configuration, preprocessing; the engine's at the end)"),
        prop("checkpoint", "TrainingCheckpointInfo | null", "The last checkpoint (null before the first)", { children: CHECKPOINT_INFO }),
        prop("pausable", "boolean", "This training can pause and write checkpoints"),
        method("on", "on(event: string, callback): this", "Follow an event", { href: nodeDocHref(`${RUN}/on`), children: EVENTS }),
        method("pause", "pause(): Promise<TrainingCheckpointInfo | null>", "Pause at the next checkpoint", { href: nodeDocHref(`${RUN}/pause`) }),
        method("resume", "resume(): Promise<void>", "Continue a paused training", { href: nodeDocHref(`${RUN}/resume`) }),
        method("cancel", "cancel(options?: { force?: boolean }): Promise<void>", "Stop the training", { href: nodeDocHref(`${RUN}/cancel`) }),
        method("then / catch / finally", "then(on_result, on_error)", "A TrainingRun is awaitable: `await training_run` gives the TrainingResult", { href: nodeDocHref(`${RUN}/then`) }),
      ],
      example: [...MLP_START, "console.log(training_run.state, training_run.pausable);"].join("\n"),
    })),
    runView("on", "Follow an event of the training", {
      intro: "Calls `callback` each time the event happens. Returns the run, so calls can be chained.",
      signature: "on(event: string, callback: (value: never) => void): this;",
      params: [req("event", '"progress" | "epoch" | "log" | "checkpoint" | "paused" | "resumed"', "The event", { children: EVENTS }), req("callback", "(value) => void", "Called with the event's value (its type is in the event's line above)")],
      returns: returns("this", "The same run (for chaining)"),
      example: [...MLP_START, `training_run.on("log", (message: string) => console.log(message)).on("checkpoint", (checkpoint_info: { path: string | null }) => console.log(checkpoint_info.path));`, "await training_run;"].join("\n"),
    }),
    runView("pause", "Pause at the next checkpoint", {
      intro: "Asks the training to stop at its next checkpoint (an epoch boundary). With `checkpoint.directory`, the checkpoint is written as a file, which `train(..., { resume_from })` can continue later, even in another process. Only a pausable training can pause: otherwise `UnsupportedOperationError`.",
      signature: "pause(): Promise<TrainingCheckpointInfo | null>;",
      params: [],
      returns: returns("Promise<TrainingCheckpointInfo | null>", "The checkpoint it paused at, or null when the training ended first", { children: CHECKPOINT_INFO }),
      example: [...MLP_START, "const checkpoint_info = await training_run.pause();", "console.log(checkpoint_info?.path);", "await training_run.resume();", "const result = await training_run;", "console.log(result.summary);"].join("\n"),
    }),
    runView("resume", "Continue a paused training", {
      intro: "Continues from the checkpoint it paused at: the result is the one the training would have had without the pause.",
      signature: "resume(): Promise<void>;",
      params: [],
      returns: returns("Promise<void>", "Resolves when the training is running again"),
      example: [...MLP_START, "await training_run.pause();", "await training_run.resume();", "const result = await training_run;", "console.log(result.converged);"].join("\n"),
    }),
    runView("cancel", "Stop the training", {
      intro: "Cooperative by default: the engine stops at its next check. `force` stops the worker thread at once (a new one replaces it). The run then rejects with `CancelledError`. A paused training is discarded (its checkpoint files stay).",
      signature: "cancel(options?: { force?: boolean }): Promise<void>;",
      params: [opt("options", "{ force?: boolean }", "{}", "How it stops", { children: [opt("force", "boolean", "false", "Stop the worker thread at once")] })],
      returns: returns("Promise<void>", "Resolves when it has stopped"),
      example: [IMPORT("RandomForestClassifier"), `import { CancelledError } from "spinoml";`, LOAD, "", `const training_dataset = await Dataset.load("customers.csv");`, `const training_run = new RandomForestClassifier().train("churned", training_dataset);`, "await training_run.cancel();", "try {", "  await training_run;", "} catch (training_error) {", "  console.log(training_error instanceof CancelledError);", "}"].join("\n"),
    }),
    view(RUN, "then", "then / catch / finally", "Await the run for its result", "method", {
      names: "LogisticRegression",
      intro: "A TrainingRun is awaitable (it implements `then`, `catch` and `finally` as a Promise does): `await training_run` gives the `TrainingResult`, or throws the training's error.",
      signature: "then<A, B>(on_result?: (result: TrainingResult) => A, on_error?: (error: unknown) => B): Promise<A | B>;",
      params: [opt("on_result", "(result: TrainingResult) => A | PromiseLike<A>", undefined, "Called with the result"), opt("on_error", "(error: unknown) => B | PromiseLike<B>", undefined, "Called with the error")],
      returns: returns("Promise<A | B>", "As a Promise's then"),
      example: [IMPORT("LogisticRegression"), "", `const result = await new LogisticRegression().train("churned", "customers.csv");`, "console.log(result.summary);"].join("\n"),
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
    intro: "A **SearchRun** is what `model.search(...)` returns. `await search_run` gives the search's result (every candidate, the best settings, the best candidate refitted, and **useBest**). It reports its progress with **on** and stops with **cancel**.",
    example: [IMPORT("KNNClassifier"), "", `const search_run = new KNNClassifier().search("churned", "customers.csv", { spaces: { n_neighbors: [3, 5, 9, 15] } });`, `search_run.on("progress", (progress: unknown) => console.log(progress));`, "const search_result = await search_run;", "console.log(search_result.best_params);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a SearchRun, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("SearchRun"),
      intro: "A SearchRun has no public constructor: `model.search(...)` returns it. Awaited, it gives the SearchResult below.",
      properties: [
        prop("state", "RunState", `Where it stands: ${RUN_STATE}`),
        method("on", 'on("progress", callback): this', "Follow the search's progress", { href: nodeDocHref(`${SEARCH}/on`) }),
        method("cancel", "cancel(options?: { force?: boolean }): Promise<void>", "Stop the search", { href: nodeDocHref(`${SEARCH}/cancel`) }),
        prop("(awaited)", "SearchResult", "What `await search_run` gives", { children: SEARCH_RESULT }),
      ],
      example: [IMPORT("KNNClassifier"), "", `const search_run = new KNNClassifier().search("churned", "customers.csv", { spaces: { n_neighbors: [3, 5] } });`, "console.log(search_run.state);", "const search_result = await search_run;", "console.log(search_result.trials.length);"].join("\n"),
    })),
    view(SEARCH, "on", "on", "Follow the search's progress", "method", {
      names: "KNNClassifier",
      intro: "Calls `callback` with the search's progress (the candidates done so far). Returns the run.",
      signature: 'on(event: "progress", callback: (value: never) => void): this;',
      params: [req("event", '"progress"', "The event"), req("callback", "(value) => void", "Called with the progress")],
      returns: returns("this", "The same run"),
      example: [IMPORT("KNNClassifier"), "", `const search_run = new KNNClassifier().search("churned", "customers.csv", { spaces: { n_neighbors: [3, 5, 9] } });`, `search_run.on("progress", (progress: unknown) => console.log(progress));`, "await search_run;"].join("\n"),
    }),
    view(SEARCH, "cancel", "cancel", "Stop the search", "method", {
      names: "KNNClassifier",
      intro: "Stops the search (cooperative, or at once with `force`); the run rejects with `CancelledError`.",
      signature: "cancel(options?: { force?: boolean }): Promise<void>;",
      params: [opt("options", "{ force?: boolean }", "{}", "How it stops", { children: [opt("force", "boolean", "false", "Stop the worker thread at once")] })],
      returns: returns("Promise<void>", "Resolves when it has stopped"),
      example: [IMPORT("KNNClassifier"), "", `const search_run = new KNNClassifier().search("churned", "customers.csv", { spaces: { n_neighbors: [3, 5, 9] } });`, "await search_run.cancel({ force: true });", "console.log(search_run.state);"].join("\n"),
    }),
  ],
);

// ── TrainingResult ────────────────────────────────────────────────────────

const RESULT = "models/TrainingResult";
const START = [IMPORT("LogisticRegression"), "", `const result = await new LogisticRegression().train("churned", "customers.csv");`];
const saveView = (id: string, summary: string, intro: string, formats?: ApiItem) =>
  view(RESULT, id, id, summary, "method", {
    names: "LogisticRegression",
    intro,
    signature: `${id}(file: string${formats ? `, options?: ${formats.type}` : ""}): Promise<string>;`,
    params: [req("file", "string", "The path to write"), ...(formats ? [formats] : [])],
    returns: returns("Promise<string>", "The path written"),
    example: [...START, `const written_path = await result.${id}("churn_${id.replace(/^save/, "").toLowerCase()}${id === "saveReport" ? ".html" : id === "savePredictionsCsv" ? ".csv" : ".json"}");`, "console.log(written_path);"].join("\n"),
  });

const resultNode = section(
  "TrainingResult",
  "TrainingResult",
  "A finished training: metrics, splits, outputs, the trained model, and the Train › Download files",
  () => ({
    kind: "overview",
    importCode: IMPORT("TrainingResult"),
    intro: [
      "A **TrainingResult** is a finished training, as No-Code's Train page shows it: the metrics of every evaluated set (**summary**, **splits**), the baselines' metrics, the held-out predictions (**outputs**), the loss history, diagnostics and warnings, and the trained model (**model**, a `TrainedModel`).",
      "Its save methods write Train › Download's files: the outputs (what Visualize Data's model charts read), the metrics, the report, the predictions and the training configuration. **TrainingResult.fromFiles** reads them back.",
    ].join("\n\n"),
    example: [...START, "console.log(result.task, result.summary);", `await result.saveReport("churn_report.html");`, `await result.model.save("churn_model.json");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a TrainingResult, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("TrainingResult"),
      intro: "A TrainingResult is what awaiting `model.train(...)` gives (its constructor is used by `train`, not by you). From files, use **TrainingResult.fromFiles**.",
      properties: [
        prop("model", "TrainedModel", `The trained model (see [TrainedModel](${nodeDocHref("models/TrainedModel")}))`),
        prop("algorithm_id", "string", "The algorithm"),
        prop("task", "string", "The resolved task: regression, binary, multiclass, clustering, anomaly or decomposition"),
        prop("target", "string | null", "The target column"),
        prop("features", "string[]", "The feature columns"),
        prop("labels", "string[] | null", "Classification: the class labels (y_true and predictions hold their indexes)"),
        prop("protocol", "Record<string, unknown>", "The evaluation protocol used"),
        prop("summary", "Record<string, Record<string, unknown>>", "Per evaluated set, each metric's value (mean over folds for a cross-validation)"),
        prop("baseline_summary", "Record<string, Record<string, unknown>>", "The same for the baseline models"),
        prop("splits", "Array<{ repeat, fold, n_train, train_metrics, evals, converged, n_iter, warnings, fit_ms }>", "Each fit of the protocol", {
          children: [field("repeat", "number", "The repeat"), field("fold", "number", "The fold"), field("n_train", "number", "Its training rows"), field("train_metrics", "Record<string, unknown>", "Its metrics on the training rows"), field("evals", "EvalSetView[]", "Each evaluated set: `{ name, row_indexes, y_true, predictions, proba, decision, scores, components, metrics, baseline_metrics }`"), field("converged", "boolean | null", "Whether it converged"), field("n_iter", "number | null", "Its iterations"), field("warnings", "string[]", "Its warnings"), field("fit_ms", "number", "Its time in milliseconds")],
        }),
        prop("outputs", "TrainingOutputSet[]", "The held-out predictions per evaluated set (No-Code's model outputs file)", { children: [field("name", "string", "The set"), field("row_indexes", "number[]", "0-based rows"), field("y_true", "number[]", "True values"), field("predictions", "number[]", "Predictions"), field("proba", "number[][] | null", "Probabilities"), field("decision", "number[] | null", "Decision values")] }),
        prop("history", "{ loss: number[] } | null", "Loss per epoch (the MLP); null otherwise"),
        prop("converged", "boolean | null", "Whether the final fit converged"),
        prop("n_train_rows", "number", "Rows of the final fit"),
        prop("introspection", "Record<string, unknown> | null", "What the model learned (coefficients, importances, centres…), as Train shows it"),
        prop("diagnostics", "Record<string, unknown> | null", "Diagnostics (residuals, inference tables…)"),
        prop("training_profile", "Record<string, unknown> | null", "The training data's profile"),
        prop("permutation_importance", "Record<string, unknown> | null", "Permutation importance, when asked"),
        prop("warnings", "string[]", "The engine's warnings"),
        prop("exploration_fit", "boolean", "The training data was made by steps that learned from all its rows (No-Code's exploration notice)"),
        prop("preprocessing", "{ steps: number; unknown_reason: string | null }", "The training data's preprocessing kept in the model file, or why it cannot be"),
        staticMethod("fromFiles", "static fromFiles(files): Promise<TrainingFiles>", "Read a training back from its files", { href: nodeDocHref(`${RESULT}/fromFiles`) }),
        method("saveOutputs", "saveOutputs(file: string): Promise<string>", "Train › Download outputs", { href: nodeDocHref(`${RESULT}/saveOutputs`) }),
        method("saveMetrics", "saveMetrics(file, options?): Promise<string>", "Train › Download metrics", { href: nodeDocHref(`${RESULT}/saveMetrics`) }),
        method("saveReport", "saveReport(file, options?): Promise<string>", "Train › Download report", { href: nodeDocHref(`${RESULT}/saveReport`) }),
        method("savePredictionsCsv", "savePredictionsCsv(file: string): Promise<string>", "Train › Download predictions", { href: nodeDocHref(`${RESULT}/savePredictionsCsv`) }),
        method("saveTrainingConfig", "saveTrainingConfig(file: string): Promise<string>", "Train › Download training configuration", { href: nodeDocHref(`${RESULT}/saveTrainingConfig`) }),
      ],
      example: [...START, "console.log(result.features, result.labels, result.splits.length);"].join("\n"),
    })),
    view(RESULT, "fromFiles", "fromFiles", "Read a training back from its files (Train › Upload)", "static method", {
      names: "TrainingResult",
      intro: "Reads the files Train › Download wrote (metrics, outputs, model), as No-Code's Train › Upload does: the summaries, the splits' metrics, the warnings, the outputs and the model. What only a training in this process has (introspection, diagnostics, history) is null. Each file can also be a ZIP the website downloaded (the same ZIP for the three is fine).",
      signature: "static fromFiles(files: TrainingFilesInput): Promise<TrainingFiles>;",
      params: [
        req("files", "TrainingFilesInput", "The files (at least one)", { children: [opt("metrics", "string", undefined, "A metrics report (`spinoml-metrics-report`)"), opt("outputs", "string", undefined, "A model outputs file (`spinoml-model-outputs`)"), opt("model", "string", undefined, "The model file (`spinoml-model`)"), opt("data", "Dataset", undefined, "The training data, to give the outputs' rows their 0-based indexes")] }),
      ],
      returns: returns("Promise<TrainingFiles>", "The training as the files hold it", {
        children: [
          field("algorithm_id", "string", "The algorithm"),
          field("task, target, labels, protocol", "…", "As in a TrainingResult (null when the files do not say)"),
          field("summary, baseline_summary, splits", "…", "The metrics, as the files hold them"),
          field("outputs", "UploadedOutputSet[] | null", "The outputs (`row_ids`, `row_indexes` with `data`)"),
          field("model", "TrainedModel | null", "The model"),
          field("dataset_fingerprint", "string | null", "The training data's fingerprint"),
          { name: "saveOutputs", kind: "method", signature: "saveOutputs(file: string): Promise<string>", summary: "Write the outputs file again" },
          { name: "saveMetrics", kind: "method", signature: 'saveMetrics(file: string, options?: { format?: "json" | "csv" }): Promise<string>', summary: "Write the metrics again (JSON or CSV)" },
        ],
      }),
      example: [IMPORT("TrainingResult"), "", `const training_files = await TrainingResult.fromFiles({ metrics: "churn_metrics.json", outputs: "churn_outputs.json", model: "churn_model.json" });`, "console.log(training_files.summary, training_files.model?.feature_names);"].join("\n"),
    }),
    saveView("saveOutputs", "Train › Download outputs", "Writes the held-out predictions (`spinoml-model-outputs`): Visualize Data's model charts read it, and `Chart.create` too (`outputs_file`)."),
    saveView("saveMetrics", "Train › Download metrics", "Writes the metrics: JSON (`spinoml-metrics-report`, the default) or CSV (from `format`, else the file's extension).", opt("options", '{ format?: "json" | "csv" }', "{}", "The format", { children: [opt("format", '"json" | "csv"', "from the extension, else json", "The file format")] })),
    saveView("saveReport", "Train › Download report", "Writes the training report: HTML (the default) or Markdown (from `format`, else the extension).", opt("options", '{ format?: "html" | "md" }', "{}", "The format", { children: [opt("format", '"html" | "md"', "from the extension, else html", "The file format")] })),
    saveView("savePredictionsCsv", "Train › Download predictions", "Writes the held-out predictions as CSV (out-of-fold for a cross-validation)."),
    saveView("saveTrainingConfig", "Train › Download training configuration", "Writes a `spinoml-training-config` file: Train's upload reads it, and `train(..., { config })` applies it."),
  ],
);

// ── TrainedModel ──────────────────────────────────────────────────────────

const TRAINED = "models/TrainedModel";
const LOADED = [IMPORT("Model"), "", `const trained_model = await Model.load("churn_model.json");`];
const trainedNode = section(
  "TrainedModel",
  "TrainedModel",
  "A trained model: predict, save, export",
  () => ({
    kind: "overview",
    importCode: IMPORT("TrainedModel"),
    intro: [
      "A **TrainedModel** is a trained model, as No-Code's model file holds it: `result.model` after a training, or `Model.load(file)`. It **predict**s new rows as No-Code's Predict does: when the model file carries the preprocessing that made its training data, raw new data goes through it first, with the values the steps learned.",
      "**save** writes the model file (No-Code's Predict and Train upload it), and **exportForeign** the linear models' PyTorch or Keras payload.",
    ].join("\n\n"),
    example: [...LOADED, `const new_customers_predictions = await trained_model.predict("new_customers.csv");`, "console.log(new_customers_predictions.predictions, new_customers_predictions.metrics);", `await new_customers_predictions.saveCsv("new_customers_predictions.csv");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a TrainedModel, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("TrainedModel"),
      intro: "Use `result.model` (after `await model.train(...)`) or `Model.load(file)`: the constructor reads a model file's object and is meant for them.",
      properties: [
        prop("algorithm_id", "string", "The algorithm"),
        prop("params", "Record<string, unknown>", "The model file's parameters (snake_case)"),
        prop("task", "string | null", "The task"),
        prop("target", "string | null", "The target column"),
        prop("feature_names", "string[]", "The features, in order"),
        prop("labels", "string[] | null", "Classification: the class labels"),
        prop("embedded_preprocessing", "boolean", "The model file carries the preprocessing that made its training data (applied to raw new data)"),
        prop("model_identity", "ModelIdentity", "The file's identity", { children: [field("file_name", "string | null", "The file's name (null for a model never saved or loaded)"), field("model_type", "string", "The model type"), field("model_fingerprint", "string | null", '"sha256:" + the SHA-256 of the file\'s bytes')] }),
        method("predict", "predict(data, row_selection?, options?): Promise<ModelOutput>", "Predict new rows", { href: nodeDocHref(`${TRAINED}/predict`) }),
        method("save", "save(file: string): Promise<string>", "Write the model file", { href: nodeDocHref(`${TRAINED}/save`) }),
        method("exportForeign", "exportForeign(format: string, file: string): Promise<string>", "Write a linear model for PyTorch or Keras", { href: nodeDocHref(`${TRAINED}/exportForeign`) }),
        method("toJSON", "toJSON(): Record<string, unknown>", "The model file's object", { href: nodeDocHref(`${TRAINED}/toJSON`) }),
      ],
      example: [...LOADED, "console.log(trained_model.algorithm_id, trained_model.feature_names, trained_model.model_identity);"].join("\n"),
    })),
    view(TRAINED, "predict", "predict", "Predict new rows, as No-Code's Predict does", "method", {
      names: "Model",
      intro: `Predicts every row of \`data\`, then keeps the selected ones. When the rows hold the target, the metrics are computed too. Rows whose columns do not match the model's features throw \`SchemaMismatchError\`. The same in the No-Code version: [Use a Trained Model](${docHref("predict")}).`,
      signature: "predict(data: string | Dataset, row_selection?: RowSelection, options?: PredictOptions): Promise<ModelOutput>;",
      params: [req("data", "string | Dataset", "The rows: a Dataset, or a file's path"), ROW_SELECTION, opt("options", "PredictOptions", "{}", "The threshold, the seed, the data's state", { children: PREDICT_OPTIONS })],
      returns: returns("Promise<ModelOutput>", "The predictions, probabilities, metrics and where they come from", { children: MODEL_OUTPUT }),
      example: [...LOADED, `const predictions = await trained_model.predict("new_customers.csv", { start: 0, stop: 100 }, { threshold: 0.4 });`, "console.log(predictions.predictions, predictions.proba);"].join("\n"),
    }),
    view(TRAINED, "save", "save", "Write the model file (Train › Download model)", "method", {
      names: "LogisticRegression",
      intro: "Writes the `spinoml-model` file: No-Code's Predict and Train upload it, and `Model.load` reads it. `.json` is added to a name without an extension.",
      signature: "save(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [...START, `const written_path = await result.model.save("churn_model.json");`, "console.log(written_path);"].join("\n"),
    }),
    view(TRAINED, "exportForeign", "exportForeign", "Write a linear model for PyTorch or Keras (Train › Download)", "method", {
      names: "Model",
      intro: "No-Code's foreign export, for the linear models only (linear, ridge, lasso, elastic net and logistic regression): the weights as a PyTorch state dict or a Keras payload. Another model, or a format it does not offer, throws `UnsupportedOperationError` (its details list the formats offered).",
      signature: "exportForeign(format: string, file: string): Promise<string>;",
      params: [req("format", '"pytorch_state_dict" | "keras"', "The format"), req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [...LOADED, `const written_path = await trained_model.exportForeign("pytorch_state_dict", "churn_model_pytorch.json");`, "console.log(written_path);"].join("\n"),
    }),
    view(TRAINED, "toJSON", "toJSON", "The model file's object", "method", {
      names: "Model",
      intro: "The object **save** writes (and `JSON.stringify(trained_model)` gives).",
      signature: "toJSON(): Record<string, unknown>;",
      params: [],
      returns: returns("Record<string, unknown>", "The model file's object"),
      example: [...LOADED, "const model_file_object = trained_model.toJSON();", "console.log(Object.keys(model_file_object));"].join("\n"),
    }),
  ],
);

// ── PredictionRun ─────────────────────────────────────────────────────────

const PRUN = "models/PredictionRun";
const predictionRunNode = section(
  "PredictionRun",
  "PredictionRun",
  "Several models' predictions on the same rows, with Predict's comparison (a prediction run file)",
  () => ({
    kind: "overview",
    importCode: IMPORT("PredictionRun"),
    intro: "A **PredictionRun** is No-Code's Predict with several models: their outputs on the same rows, their metrics and the comparison between them, saved as a `spinoml-prediction-run` file that Predict opens. Make one from `predictMany`'s outputs with **PredictionRun.of**, or read one with **PredictionRun.load**.",
    example: [IMPORT("Model, PredictionRun, predictMany"), "", `const first_model = await Model.load("logistic_model.json");`, `const second_model = await Model.load("forest_model.json");`, `const model_outputs = await predictMany([first_model, second_model], "test.csv");`, "const prediction_run = await PredictionRun.of(model_outputs);", `await prediction_run.save("churn_prediction_run.json");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a PredictionRun, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT("PredictionRun"),
      intro: "A PredictionRun has no public constructor: use **PredictionRun.of** or **PredictionRun.load**.",
      properties: [
        prop("dataset", "{ name: string; fingerprint: string }", "The data predicted"),
        prop("created_at", "string", "When (ISO 8601)"),
        prop("outputs", "Array<{ model, row_ids, predictions, proba, class_labels, metrics }>", "Each model's label, predictions, probabilities and metrics, as Predict shows an imported run"),
        prop("comparison", "unknown[]", "Predict's comparison between the models (snake_case)"),
        staticMethod("of", "static of(outputs: readonly ModelOutput[]): Promise<PredictionRun>", "The run of predictMany's outputs", { href: nodeDocHref(`${PRUN}/of`) }),
        staticMethod("load", "static load(file: string): Promise<PredictionRun>", "Read a prediction run file", { href: nodeDocHref(`${PRUN}/load`) }),
        method("models", "models(): Promise<TrainedModel[]>", "The run's models", { href: nodeDocHref(`${PRUN}/models`) }),
        method("save", "save(file: string): Promise<string>", "Write the prediction run file", { href: nodeDocHref(`${PRUN}/save`) }),
        method("toJSON", "toJSON(): PredictionRunFile", "The file's object", { href: nodeDocHref(`${PRUN}/toJSON`) }),
      ],
      example: [IMPORT("PredictionRun"), "", `const prediction_run = await PredictionRun.load("churn_prediction_run.json");`, "console.log(prediction_run.dataset, prediction_run.outputs.map((output) => output.model));"].join("\n"),
    })),
    view(PRUN, "of", "of", "The run of predictMany's outputs, with Predict's comparison", "static method", {
      names: "Model, PredictionRun, predictMany",
      intro: "Builds the run from outputs of the same data (`predictMany`'s), and computes Predict's comparison.",
      signature: "static of(outputs: readonly ModelOutput[]): Promise<PredictionRun>;",
      params: [req("outputs", "readonly ModelOutput[]", "The models' outputs on the same data")],
      returns: returns("Promise<PredictionRun>", "The run"),
      example: [IMPORT("Model, PredictionRun, predictMany"), "", `const trained_models = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];`, `const model_outputs = await predictMany(trained_models, "test.csv");`, "const prediction_run = await PredictionRun.of(model_outputs);", "console.log(prediction_run.comparison);"].join("\n"),
    }),
    view(PRUN, "load", "load", "Read a prediction run file", "static method", {
      names: "PredictionRun",
      intro: `Reads a \`spinoml-prediction-run\` file (Predict › Download, or **save**). ${ZIP_NOTE}`,
      signature: "static load(file: string): Promise<PredictionRun>;",
      params: [req("file", "string", "The file's path")],
      returns: returns("Promise<PredictionRun>", "The run"),
      example: [IMPORT("PredictionRun"), "", `const prediction_run = await PredictionRun.load("churn_prediction_run.json");`, "console.log(prediction_run.created_at);"].join("\n"),
    }),
    view(PRUN, "models", "models", "The run's models", "method", {
      names: "PredictionRun",
      intro: "The models stored in the run, as Predict adds them back.",
      signature: "models(): Promise<TrainedModel[]>;",
      params: [],
      returns: returns("Promise<TrainedModel[]>", "The trained models"),
      example: [IMPORT("PredictionRun"), "", `const prediction_run = await PredictionRun.load("churn_prediction_run.json");`, "const trained_models = await prediction_run.models();", "console.log(trained_models.map((trained_model) => trained_model.algorithm_id));"].join("\n"),
    }),
    view(PRUN, "save", "save", "Write the prediction run file", "method", {
      names: "PredictionRun",
      intro: "Writes the `spinoml-prediction-run` file: No-Code's Predict uploads it. `.json` is added to a name without an extension.",
      signature: "save(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT("PredictionRun"), "", `const prediction_run = await PredictionRun.load("churn_prediction_run.json");`, `const written_path = await prediction_run.save("churn_prediction_run_copy.json");`, "console.log(written_path);"].join("\n"),
    }),
    view(PRUN, "toJSON", "toJSON", "The prediction run file's object", "method", {
      names: "PredictionRun",
      intro: "The object **save** writes.",
      signature: "toJSON(): PredictionRunFile;",
      params: [],
      returns: returns("PredictionRunFile", "The file's object"),
      example: [IMPORT("PredictionRun"), "", `const prediction_run = await PredictionRun.load("churn_prediction_run.json");`, "console.log(JSON.stringify(prediction_run.toJSON()).length);"].join("\n"),
    }),
  ],
);

// ── Functions ─────────────────────────────────────────────────────────────

const functions: DocNode[] = [
  leaf("MODEL_CLASSES", "MODEL_CLASSES", "Every model class, by algorithm id", () => ({
    kind: "instantiate",
    importCode: IMPORT("MODEL_CLASSES"),
    intro: "**MODEL_CLASSES** is an object (not a function): each algorithm id gives its model class, to create a model from an id known only at run time. `new MODEL_CLASSES.logistic_regression()` is `new LogisticRegression()`.",
    properties: [prop("[algorithm_id]", "new (params?) => Model", 'A model class, for each id of `Model.list({ include_baselines: true })` (for example **logistic_regression**, **random_forest_classifier**, **kmeans**)')],
    example: [IMPORT("MODEL_CLASSES"), "", "const algorithm_ids = Object.keys(MODEL_CLASSES);", "const model_class = MODEL_CLASSES.kmeans!;", "const model = new model_class();", "console.log(algorithm_ids.length, model.algorithm_id);"].join("\n"),
  })),
  view("models", "predictMany", "predictMany", "Several models on the same rows, in parallel", "function", {
    names: "Model, predictMany",
    intro: "Predicts the same rows with several models, one job per model on the worker threads: the outputs are each `trained_model.predict(...)`'s.",
    signature: "function predictMany(models: readonly TrainedModel[], data: string | Dataset, row_selection?: RowSelection, options?: PredictOptions): Promise<ModelOutput[]>;",
    params: [req("models", "readonly TrainedModel[]", "The models"), req("data", "string | Dataset", "The rows: a Dataset, or a file's path"), ROW_SELECTION, opt("options", "PredictOptions", "{}", "As `predict`'s", { children: PREDICT_OPTIONS })],
    returns: returns("Promise<ModelOutput[]>", "One output per model, in the order of `models`", { children: MODEL_OUTPUT }),
    example: [IMPORT("Model, predictMany"), "", `const trained_models = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];`, `const model_outputs = await predictMany(trained_models, "test.csv");`, "console.log(model_outputs.map((model_output) => model_output.metrics.values));"].join("\n"),
  }),
  view("models", "compareModels", "compareModels", "Predict's comparison of several models' outputs", "function", {
    names: "Model, compareModels, predictMany",
    intro: "Compares the models of `predictMany`'s outputs as No-Code's Predict does: a statistical test for every pair of models, and the standings per metric.",
    signature: "function compareModels(outputs: readonly ModelOutput[]): Promise<{ pairs: unknown[]; ranking: RankingView | null }>;",
    params: [req("outputs", "readonly ModelOutput[]", "Outputs of the same rows (with the true values)")],
    returns: returns("Promise<{ pairs: unknown[]; ranking: RankingView | null }>", "The comparison", {
      children: [field("pairs", "unknown[]", "Every pair of models: the tests and their guards"), field("ranking", "RankingView | null", "Per metric that can rank models: `{ id, label, direction, standings: [{ model, value, rank, place }] }`")],
    }),
    example: [IMPORT("Model, compareModels, predictMany"), "", `const trained_models = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];`, `const model_outputs = await predictMany(trained_models, "test.csv");`, "const comparison = await compareModels(model_outputs);", "console.log(comparison.ranking);"].join("\n"),
  }),
];

export const modelsModule: DocNode = section(
  "models",
  "spinoml/models",
  "The 26 model classes, training, search, trained models and predictions",
  () => ({
    kind: "overview",
    importCode: `import * as models from "spinoml/models";`,
    intro: [
      "`spinoml/models` is No-Code's Create Model, Train a Model and Predict.",
      `- **Model** and the 26 model classes (\`LinearRegression\`, \`LogisticRegression\`, \`RandomForestClassifier\`, \`KMeans\`, \`MLP\`…): create a model, then **train** or **search** it.\n- **TrainingRun** and **SearchRun**: a training or search in progress.\n- **TrainingResult**: a finished training, its metrics and files.\n- **TrainedModel**: a trained model; it predicts and saves.\n- **PredictionRun**, **predictMany** and **compareModels**: several models on the same rows.`,
      "Everything here is also exported by `spinoml`.",
    ].join("\n\n"),
    example: [`import * as models from "spinoml/models";`, `import { Dataset } from "spinoml/data";`, "", `const training_dataset = await Dataset.load("customers.csv");`, "const model = new models.GradientBoostingClassifier();", `const result = await model.train("churned", training_dataset);`, `const predictions = await result.model.predict("new_customers.csv");`, "console.log(predictions.predictions);"].join("\n"),
  }),
  [modelNode, ...modelClassNodes(), trainingRunNode, searchRunNode, resultNode, trainedNode, predictionRunNode, ...functions],
);
