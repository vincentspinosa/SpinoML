/** The Documentation of `spinoml`, the main entry: SpinoML (the runtime) and the errors. */
import { docHref } from "../../pages/docs/reference";
import { field, leaf, opt, prop, returns, section, type ApiItem, type DocNode } from "./model";
import { FEATURES } from "./shared";

const IMPORT = `import { SpinoML } from "spinoml";`;

export const CONFIGURE_OPTIONS: ApiItem[] = [opt("workers", "number", "the number of CPUs − 1, at least 1", "How many worker threads. Each has its own engine", { detail: "A whole number ≥ 1. One computation uses one thread." }), opt("maxJobsPerWorker", "number | null", "null", "Replace a worker thread after this many computations. `null`: only when its engine has grown large in memory", { detail: "A whole number ≥ 1." }), opt("enginePath", "string | null", "null", "Read the engine from this file instead of the copy the package holds", { detail: `Only for special bundles: see [Bundlers](${docHref("integrate/bundlers")}). The file is \`dist/engine/spinoml-engine.wasm\` in the package.` }), opt("workerPath", "string | null", "null", "Read the worker threads' program from this file instead of the copy the package holds", { detail: `Only for special bundles: see [Bundlers](${docHref("integrate/bundlers")}). The file is \`dist/runtime/worker-host.cjs\` in the package.` })];
export const VERSION_INFO: ApiItem[] = [field("package", "string", "The package's version"), field("engine", "string", "The engine's version"), field("engineIdentity", "string | null", "The running engine's identity (version reported by the binary, SIMD), or null before it is loaded")];

const runtimeNode = section(
  "SpinoML",
  "SpinoML",
  "The runtime: worker threads, the engine, the versions",
  () => ({
    kind: "overview",
    importCode: IMPORT,
    intro: [
      "`SpinoML` is an object (not a class) that controls the runtime. Computations run on a pool of worker threads, each with its own copy of the WebAssembly engine, so several trainings or predictions run at once and your code is never blocked. The pool starts on first use: you do not need to call anything first.",
      "- **configure** sets the number of worker threads.\n- **ready** loads the engine ahead of time.\n- **close** stops the worker threads (a script then exits at once).\n- **version** says which package and engine run.",
    ].join("\n\n"),
    properties: [prop("version", "VersionInfo", "The package's and the engine's versions", { children: VERSION_INFO })],
    example: [IMPORT, "", "SpinoML.configure({ workers: 4 });", "await SpinoML.ready();", "console.log(SpinoML.version);", "await SpinoML.close();"].join("\n"),
  }),
  [
    leaf("configure", "configure", "Set the number of worker threads", () => ({
      kind: "method",
      importCode: IMPORT,
      intro: "Sets the worker pool's size. Call it before the computations start (or after they end): while computations run, it throws `OptionError`.",
      signature: "SpinoML.configure(options?: ConfigureOptions): void;",
      params: [opt("options", "ConfigureOptions", "{}", "The pool's settings", { children: CONFIGURE_OPTIONS })],
      returns: returns("void", "Nothing"),
      example: [IMPORT, "", "SpinoML.configure({ workers: 2, maxJobsPerWorker: 20 });"].join("\n"),
    })),
    leaf("ready", "ready", "Load the engine ahead of time", () => ({
      kind: "method",
      importCode: IMPORT,
      intro: "Loads the engine on this thread and on the worker threads, so the first computation does not wait for it. The engine loads by itself on first use otherwise. A failure throws `EngineError`.",
      signature: "SpinoML.ready(): Promise<void>;",
      params: [],
      returns: returns("Promise<void>", "Resolves when the engine is loaded"),
      example: [IMPORT, "", "await SpinoML.ready();", "console.log(SpinoML.version.engineIdentity);"].join("\n"),
    })),
    leaf("close", "close", "Stop the worker threads", () => ({
      kind: "method",
      importCode: IMPORT,
      intro: "Stops the worker threads; queued and running computations fail with `CancelledError`. The pool starts again on the next computation. Idle workers never keep Node.js running, so `close` is only needed to stop work in progress.",
      signature: "SpinoML.close(): Promise<void>;",
      params: [],
      returns: returns("Promise<void>", "Resolves when the threads have stopped"),
      example: [IMPORT, "", "await SpinoML.close();"].join("\n"),
    })),
  ],
);

// ── Errors ────────────────────────────────────────────────────────────────

interface ErrorInfo {
  name: string;
  code: string;
  parent?: string;
  when: string;
  details?: ApiItem[];
  extra?: ApiItem[];
}

const ERRORS: ErrorInfo[] = [
  { name: "FileError", code: "FILE", when: "A file is missing, unreadable or unwritable.", details: [field("path", "string", "The file"), field("errno", "string | undefined", "The code of Node.js, such as `ENOENT` (the file does not exist)")] },
  { name: "EncodingError", code: "ENCODING", when: "The file's encoding is unsupported or its bytes cannot be decoded.", details: [field("reasons", "string[]", "What went wrong"), field("file", "string", "The file")] },
  { name: "CsvError", code: "CSV", when: "The CSV is malformed.", details: [field("reasons", "string[]", "What went wrong"), field("file", "string", "The file")] },
  { name: "DatasetNeedsFixingError", code: "DATASET_NEEDS_FIXING", when: "The dataset's import failed: fix it first with `fixData`.", details: [field("dataset", "string", "The dataset"), field("stage", "string", "Where the reading stopped: `decode` or `commit`"), field("reasons", "string[]", "Why")] },
  { name: "OptionError", code: "OPTION", when: "An option or parameter is unknown, of the wrong type, out of range, or does not apply.", details: [field("option", "string | undefined", "The option that is wrong"), field("unknown", "string[] | undefined", "The names that do not exist"), field("known", "string[] | undefined", "The names that exist"), field("suggestions", "string[] | undefined", "The closest names"), field("blockers", "object[] | undefined", "For a training: what stops it, as in **blockers** of **preflight**")] },
  { name: "ColumnNotFoundError", code: "COLUMN_NOT_FOUND", when: "A column does not exist.", details: [field("column", "string | number", "The column asked for"), field("suggestions", "string[] | undefined", "The closest names")] },
  { name: "ColumnTypeError", code: "COLUMN_TYPE", when: "A column type is invalid, or a type change fails on some rows.", details: [field("column", "string | undefined", "The column"), field("failingRows", "number[] | undefined", "The rows that can't be converted, from 0"), field("reasons", "string[] | undefined", "Every problem")] },
  { name: "ModelFormatError", code: "MODEL_FORMAT", when: "A model file is invalid or incomplete." },
  { name: "UnsupportedFormatError", code: "UNSUPPORTED_FORMAT", when: "A file's format, kind or major version is unknown (model, script, checkpoint, chart): a newer file needs a newer version of the package.", details: [field("path", "string | undefined", "The file"), field("formats", "string[] | undefined", "The formats expected")] },
  { name: "UnsupportedOperationError", code: "UNSUPPORTED_OPERATION", when: "The operation does not exist for this object (pausing a model that cannot pause…).", details: [field("kind", "string | undefined", "For a chart: its name"), field("source", "string | undefined", "For a chart: what it was drawn from"), field("option", "string | undefined", "The option that does not apply")] },
  { name: "SchemaMismatchError", code: "SCHEMA_MISMATCH", when: "The model's features and the data's columns do not match: a column is missing, or its type, its unit or the way it was read is not that of the training.", details: [field("model", "string", "The model"), field("errors", "string[] | undefined", "Every problem"), field("column", "string | undefined", "The column"), field("row", "number | undefined", "The row, from 0"), field("type", "string | undefined", "The type expected")] },
  { name: "PreprocessingStateError", code: "PREPROCESSING_STATE", when: "A step of the preparation cannot run on these rows, in a training or in a prediction: for example, a category never seen in training. Also when new rows, or validation data, were prepared apart, with values of their own, or look already prepared.", details: [field("causes", "string[] | undefined", "The messages of the steps"), field("operations", "string[] | undefined", "The steps that the rows went through"), field("columns", "string[] | undefined", "The columns that look already prepared"), field("option", "string | undefined", "The option that says it: **dataState**"), field("model", "string | undefined", "The model")] },
  { name: "RowSelectionError", code: "ROW_SELECTION", when: "The rows asked for are invalid.", details: [field("nRows", "number | undefined", "The number of rows"), field("row", "number | undefined", "The row that does not exist"), field("selection", "RowSelection", "What was asked")] },
  { name: "ScriptError", code: "(that of the class below it)", when: "A DataScript problem; it is the parent of ScriptFormatError, ScriptValidationError and ScriptInputError." },
  { name: "ScriptFormatError", code: "SCRIPT_FORMAT", parent: "ScriptError", when: "A script file is invalid." },
  { name: "ScriptValidationError", code: "SCRIPT_VALIDATION", parent: "ScriptError", when: "A step of a script is invalid on these data.", details: [field("steps", "object[]", "The steps with errors, as in **steps** of **validate**"), field("unmatchedColumns", "string[]", "The columns that the data do not have")] },
  { name: "ScriptInputError", code: "SCRIPT_INPUT", parent: "ScriptError", when: "A script's inputs are wrong (datasets not combined, unknown letters).", details: [field("inputErrors", "string[]", "Every problem"), field("letters", "string[] | undefined", "The letters of the datasets")] },
  { name: "SplitError", code: "SPLIT", when: "The split percentages or the stratify column are invalid.", details: [field("outputErrors", "string[] | undefined", "Every problem"), field("problems", "string[] | undefined", "Every problem of **output**")] },
  { name: "FixFailedError", code: "FIX_FAILED", when: "The fixed table still cannot be imported. Nothing was written.", extra: [prop("report", "Readonly<Record<string, unknown>>", "What was tried", { children: [field("reasons", "string[]", "Why the table still can't be read"), field("problemsFound", "FixProblem[]", "The errors found"), field("stepsApplied", "FixStep[]", "The steps that ran"), field("notes", "object[]", "What was changed")] })] },
  { name: "OutputCollisionError", code: "OUTPUT_COLLISION", when: "An output path equals an input file, or two outputs would be the same file.", details: [field("paths", "string[] | undefined", "The paths that are the same"), field("input", "string | undefined", "The file read"), field("output", "string | undefined", "The file to write")] },
  { name: "CheckpointMismatchError", code: "CHECKPOINT_MISMATCH", when: "A checkpoint belongs to another training.", details: [field("checkpointKey", "string", "The training of the checkpoint"), field("trainingKey", "string", "This training")] },
  { name: "CancelledError", code: "CANCELLED", when: "The run was cancelled (**cancel**, or `SpinoML.close`)." },
  { name: "EngineError", code: "ENGINE", when: "The computation engine could not load, or failed while running.", details: [field("causes", "string[] | undefined", "The engine's messages")] },
  { name: "MemoryLimitError", code: "MEMORY_LIMIT", when: "A dataset, or a work on it (a training, a script, a repair, an export…), needs more memory than SpinoML may use, or a model is too large to be saved. Your program keeps running: catch this error to answer with your own message.", details: [field("dataset", "string | undefined", "The name of the dataset (not given for a model that is too large to be saved)"), field("requiredBytes", "number", "The memory that is needed: about, or at least for a computation that stopped on the way"), field("availableBytes", "number", "The memory that SpinoML may use: the limit of Node.js, or half of the memory of the computer if it is more")] },
  { name: "OptionalDependencyError", code: "OPTIONAL_DEPENDENCY", when: "A PNG or PDF export needs an optional package that is not installed: `@resvg/resvg-js` for PNG, `@resvg/resvg-js` and `jpeg-js` for PDF.", details: [field("package", "string", "The package to install")] },
];

const errorProperties = (e: ErrorInfo): ApiItem[] => [
  prop("name", "string", `"${e.name}"`),
  prop("code", "string", /^[A-Z_]+$/.test(e.code) ? `Always \`"${e.code}"\`: test it in your code instead of the message` : "A stable code, to test in your code instead of the message: the page of each error gives it"),
  prop("message", "string", "What went wrong"),
  prop("details", "Readonly<Record<string, unknown>>", "Facts about the error (the option, the column, the file…)", e.details ? { children: e.details } : {}),
  ...(e.extra ?? []),
  prop("cause", "unknown", "The original error, when there is one"),
];

const errorNodes: DocNode[] = ERRORS.map((e) =>
  leaf(e.name, e.name, e.when.replace(/\.$/, ""), () => ({
    kind: "instantiate",
    importCode: `import { ${e.name} } from "spinoml";`,
    intro: `${e.name} is thrown when: ${e.when.charAt(0).toLowerCase()}${e.when.slice(1)} It extends ${e.parent ? `\`${e.parent}\`, which extends ` : ""}\`SpinoMLError\`. You do not create it: catch it and test it with \`instanceof\`.`,
    properties: errorProperties(e),
    example: [`import { ${e.name} } from "spinoml";`, `import { Dataset } from "spinoml/data";`, "", "try {", `  await Dataset.load("customers.csv");`, "} catch (loadError) {", `  if (loadError instanceof ${e.name}) console.log(loadError.code, loadError.message, loadError.details);`, "  else throw loadError;", "}"].join("\n"),
  })),
);

const baseErrorNode = leaf("SpinoMLError", "SpinoMLError", "The parent class of every error the package throws", () => ({
  kind: "instantiate",
  importCode: `import { SpinoMLError } from "spinoml";`,
  intro: "`SpinoMLError` extends `Error` and is the parent of every error class below: `error instanceof SpinoMLError` tells an error of SpinoML from any other. You do not create it.",
  properties: errorProperties({ name: "SpinoMLError", code: "", when: "" }),
  example: [`import { SpinoMLError } from "spinoml";`, `import { Dataset } from "spinoml/data";`, "", "try {", `  await Dataset.load("customers.csv");`, "} catch (loadError) {", "  if (loadError instanceof SpinoMLError) console.log(loadError.code, loadError.details);", "  else throw loadError;", "}"].join("\n"),
}));

const isCancellationNode = leaf("isCancellation", "isCancellation", "Whether an error is a cancellation", () => ({
  kind: "function",
  importCode: `import { isCancellation } from "spinoml";`,
  intro: "true for a `CancelledError`, and for the engine's own cancellation errors coming back from a worker thread: use it to tell a cancelled run from a failed one.",
  signature: "function isCancellation(err: unknown): boolean;",
  params: [{ name: "err", kind: "parameter", type: "unknown", required: true, summary: "The error caught" }],
  returns: returns("boolean", "true when the error is a cancellation"),
  example: [`import { isCancellation } from "spinoml";`, `import { RandomForestClassifier } from "spinoml/models";`, "", FEATURES, `const trainingRun = new RandomForestClassifier().train("churned", "customers.csv", { features });`, "await trainingRun.cancel();", "try {", "  await trainingRun;", "} catch (trainingError) {", "  console.log(isCancellation(trainingError));", "}"].join("\n"),
}));

const errorsNode = section(
  "errors",
  "Errors",
  "Every error the package throws: a SpinoMLError with a code and details",
  () => ({
    kind: "overview",
    importCode: `import { SpinoMLError, OptionError, FileError } from "spinoml";`,
    intro: [
      "Every error the package throws is a `SpinoMLError` subclass (the classes below), with a stable **code**, a **message** and **details**. Errors are ordinary thrown errors (rejected promises): the package never exits the process.",
      "Test an error with `instanceof` (the class) or its **code**, not its message.",
    ].join("\n\n"),
    properties: [prop("SpinoMLError", "class", "The parent of every error below", { children: errorProperties({ name: "SpinoMLError", code: "", when: "" }) })],
    example: [`import { SpinoMLError, OptionError } from "spinoml";`, `import { LogisticRegression } from "spinoml/models";`, "", "try {", "  new LogisticRegression({ C: -1 });", "} catch (modelError) {", "  if (modelError instanceof OptionError) console.log(modelError.message);", "  else if (modelError instanceof SpinoMLError) console.log(modelError.code);", "  else throw modelError;", "}"].join("\n"),
  }),
  [baseErrorNode, ...errorNodes, isCancellationNode],
);

export const rootModule: DocNode = section(
  "spinoml",
  "spinoml",
  "The main entry: everything, the runtime and the errors",
  () => ({
    kind: "overview",
    importCode: `import * as spinoml from "spinoml";`,
    intro: [
      "`spinoml` is the package's main entry. It exports everything of [spinoml/data](" + docHref("data") + "), [spinoml/models](" + docHref("models") + ") and [spinoml/charts](" + docHref("charts") + "), plus the runtime (`SpinoML`) and the error classes. The preprocessing functions are only in [spinoml/preprocessing](" + docHref("preprocessing") + ").",
      "This Documentation shows each import from its own module (`spinoml/data`, `spinoml/models`…), but `import { Dataset, LogisticRegression } from \"spinoml\"` works the same.",
    ].join("\n\n"),
    example: [`import * as spinoml from "spinoml";`, "", "const dataset = await spinoml.Dataset.tutorial();", 'const result = await new spinoml.LogisticRegression().train("diagnosis", dataset);', "console.log(result.summary);", "console.log(spinoml.SpinoML.version);"].join("\n"),
  }),
  [runtimeNode, errorsNode],
);
