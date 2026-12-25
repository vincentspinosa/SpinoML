/** The NodeJS Documentation's `spinoml` main entry: SpinoML (the runtime) and the errors (SDK Implementation, Step 14, B). */
import { nodeDocHref } from "../../ui/pages/docs/reference";
import { field, leaf, opt, prop, returns, section, type ApiItem, type DocNode } from "./model";

const IMPORT = `import { SpinoML } from "spinoml";`;

const runtimeNode = section(
  "SpinoML",
  "SpinoML",
  "The runtime: worker threads, the engine, the versions",
  () => ({
    kind: "overview",
    importCode: IMPORT,
    intro: [
      "**SpinoML** is an object (not a class) that controls the runtime. Computations run on a pool of worker threads, each with its own copy of the WebAssembly engine, so several trainings or predictions run at once and your code is never blocked. The pool starts on first use: you do not need to call anything first.",
      "- **configure** sets the number of worker threads.\n- **ready** loads the engine ahead of time.\n- **close** stops the worker threads (a script then exits at once).\n- **version** says which SDK and engine run.",
    ].join("\n\n"),
    properties: [prop("version", "VersionInfo", "The SDK's and the engine's versions", { children: [field("sdk", "string", "The SDK's version"), field("engine", "string", "The engine's version"), field("engine_identity", "string | null", "The running engine's identity (version reported by the binary, SIMD), or null before it is loaded")] })],
    example: [IMPORT, "", "SpinoML.configure({ workers: 4 });", "await SpinoML.ready();", "console.log(SpinoML.version);", "await SpinoML.close();"].join("\n"),
  }),
  [
    leaf("configure", "configure", "Set the number of worker threads", () => ({
      kind: "method",
      importCode: IMPORT,
      intro: "Sets the worker pool's size. Call it before the computations start (or after they end): while computations run, it throws `OptionError`.",
      signature: "SpinoML.configure(options?: ConfigureOptions): void;",
      params: [opt("options", "ConfigureOptions", "{}", "The pool's settings", { children: [opt("workers", "number", "the number of CPUs − 1, at least 1", "Worker threads, each with its own engine"), opt("max_jobs_per_worker", "number", "50", "A worker thread is replaced after this many jobs, to cap engine memory growth")] })],
      returns: returns("void", "Nothing"),
      example: [IMPORT, "", "SpinoML.configure({ workers: 2, max_jobs_per_worker: 20 });"].join("\n"),
    })),
    leaf("ready", "ready", "Load the engine ahead of time", () => ({
      kind: "method",
      importCode: IMPORT,
      intro: "Loads the engine on this thread and on the worker threads, so the first computation does not wait for it. The engine loads by itself on first use otherwise. A failure throws `EngineError`.",
      signature: "SpinoML.ready(): Promise<void>;",
      params: [],
      returns: returns("Promise<void>", "Resolves when the engine is loaded"),
      example: [IMPORT, "", "await SpinoML.ready();", "console.log(SpinoML.version.engine_identity);"].join("\n"),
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
  parent?: string;
  when: string;
  details?: ApiItem[];
  extra?: ApiItem[];
}

const ERRORS: ErrorInfo[] = [
  { name: "FileError", when: "A file is missing, unreadable or unwritable.", details: [field("path", "string", "The file"), field("errno", "string | undefined", "The Node error code, such as ENOENT")] },
  { name: "EncodingError", when: "The file's encoding is unsupported or its bytes cannot be decoded." },
  { name: "CsvError", when: "The CSV is malformed." },
  { name: "DatasetNeedsFixingError", when: "The dataset's import failed: fix it first with `fixData`." },
  { name: "OptionError", when: "An option or parameter is unknown, of the wrong type, out of range, or does not apply." },
  { name: "ColumnNotFoundError", when: "A column does not exist.", details: [field("column", "string | number", "The column asked for"), field("suggestions", "string[] | undefined", "The closest names")] },
  { name: "ColumnTypeError", when: "A column type is invalid, or a type change fails on some rows.", details: [field("failing_rows", "number[] | undefined", "The rows that fail")] },
  { name: "ModelFormatError", when: "A model file is invalid or incomplete." },
  { name: "UnsupportedFormatError", when: "A file's format, kind or major version is unknown (model, script, checkpoint, chart): a newer file needs a newer SDK." },
  { name: "UnsupportedOperationError", when: "The operation does not exist for this object (predicting with DBSCAN, pausing a model that cannot pause…)." },
  { name: "SchemaMismatchError", when: "The model's features and the dataset's columns do not match." },
  { name: "PreprocessingStateError", when: "A model's kept preprocessing cannot be applied to these rows." },
  { name: "RowSelectionError", when: "The rows asked for are invalid." },
  { name: "ScriptError", when: "A DataScript problem; it is the parent of ScriptFormatError, ScriptValidationError and ScriptInputError." },
  { name: "ScriptFormatError", parent: "ScriptError", when: "A script file is invalid." },
  { name: "ScriptValidationError", parent: "ScriptError", when: "A step of a script is invalid on these data." },
  { name: "ScriptInputError", parent: "ScriptError", when: "A script's inputs are wrong (datasets not combined, unknown letters)." },
  { name: "SplitError", when: "The split percentages or the stratify column are invalid." },
  { name: "FixFailedError", when: "The fixed table still cannot be imported. Nothing was written.", extra: [prop("report", "Readonly<Record<string, unknown>>", "The reasons, the notes and the steps applied")] },
  { name: "CellIndexError", when: "A cell index is out of range." },
  { name: "OutputCollisionError", when: "An output path equals an input file, or two outputs would be the same file." },
  { name: "StaleDatasetError", when: "The source file changed since it was loaded." },
  { name: "CheckpointMismatchError", when: "A checkpoint belongs to another training." },
  { name: "CancelledError", when: "The run was cancelled (`cancel`, or `SpinoML.close`)." },
  { name: "EngineError", when: "The computation engine could not load, or failed while running.", details: [field("causes", "string[] | undefined", "The engine's messages")] },
  { name: "OptionalDependencyError", when: "A PNG or PDF export needs an optional package that is not installed: `@resvg/resvg-js` for PNG, `@resvg/resvg-js` and `jpeg-js` for PDF.", details: [field("package", "string", "The package to install")] },
];

const errorProperties = (e: ErrorInfo): ApiItem[] => [
  prop("name", "string", `"${e.name}"`),
  prop("code", "string", "A stable code, to test in your code instead of the message"),
  prop("message", "string", "What went wrong (No-Code's wording where it has one)"),
  prop("details", "Readonly<Record<string, unknown>>", "Facts about the error (the option, the column, the file…)", e.details ? { children: e.details } : {}),
  ...(e.extra ?? []),
  prop("cause", "unknown", "The original error, when there is one"),
];

const errorNodes: DocNode[] = ERRORS.map((e) =>
  leaf(e.name, e.name, e.when.replace(/\.$/, ""), () => ({
    kind: "instantiate",
    importCode: `import { ${e.name} } from "spinoml";`,
    intro: `**${e.name}** is thrown when: ${e.when.charAt(0).toLowerCase()}${e.when.slice(1)} It extends ${e.parent ? `\`${e.parent}\`, which extends ` : ""}\`SpinoMLError\`. You do not create it: catch it and test it with \`instanceof\`.`,
    properties: errorProperties(e),
    example: [`import { ${e.name} } from "spinoml";`, `import { Dataset } from "spinoml/data";`, "", "try {", `  await Dataset.load("customers.csv");`, "} catch (load_error) {", `  if (load_error instanceof ${e.name}) console.log(load_error.code, load_error.message, load_error.details);`, "  else throw load_error;", "}"].join("\n"),
  })),
);

const baseErrorNode = leaf("SpinoMLError", "SpinoMLError", "The parent class of every error the SDK throws", () => ({
  kind: "instantiate",
  importCode: `import { SpinoMLError } from "spinoml";`,
  intro: "**SpinoMLError** extends `Error` and is the parent of every error class below: `error instanceof SpinoMLError` tells an error of the SDK from any other. You do not create it.",
  properties: errorProperties({ name: "SpinoMLError", when: "" }),
  example: [`import { SpinoMLError } from "spinoml";`, `import { Dataset } from "spinoml/data";`, "", "try {", `  await Dataset.load("customers.csv");`, "} catch (load_error) {", "  if (load_error instanceof SpinoMLError) console.log(load_error.code, load_error.details);", "  else throw load_error;", "}"].join("\n"),
}));

const isCancellationNode = leaf("isCancellation", "isCancellation", "Whether an error is a cancellation", () => ({
  kind: "function",
  importCode: `import { isCancellation } from "spinoml";`,
  intro: "true for a `CancelledError`, and for the engine's own cancellation errors coming back from a worker thread: use it to tell a cancelled run from a failed one.",
  signature: "function isCancellation(err: unknown): boolean;",
  params: [{ name: "err", kind: "parameter", type: "unknown", required: true, summary: "The error caught" }],
  returns: returns("boolean", "true when the error is a cancellation"),
  example: [`import { isCancellation } from "spinoml";`, `import { RandomForestClassifier } from "spinoml/models";`, "", `const training_run = new RandomForestClassifier().train("churned", "customers.csv");`, "await training_run.cancel();", "try {", "  await training_run;", "} catch (training_error) {", "  console.log(isCancellation(training_error));", "}"].join("\n"),
}));

const errorsNode = section(
  "errors",
  "Errors",
  "Every error the SDK throws: a SpinoMLError with a code and details",
  () => ({
    kind: "overview",
    importCode: `import { SpinoMLError, OptionError, FileError } from "spinoml";`,
    intro: [
      "Every error the SDK throws is a **SpinoMLError** subclass (the classes below), with a stable **code**, a **message** in No-Code's wording where it has one, and **details**. Errors are ordinary thrown errors (rejected promises): the SDK never exits the process.",
      "Test an error with `instanceof` (the class) or its **code**, not its message.",
    ].join("\n\n"),
    properties: [prop("SpinoMLError", "class", "The parent of every error below", { children: errorProperties({ name: "SpinoMLError", when: "" }) })],
    example: [`import { SpinoMLError, OptionError } from "spinoml";`, `import { LogisticRegression } from "spinoml/models";`, "", "try {", "  new LogisticRegression({ c: -1 });", "} catch (model_error) {", "  if (model_error instanceof OptionError) console.log(model_error.message);", "  else if (model_error instanceof SpinoMLError) console.log(model_error.code);", "  else throw model_error;", "}"].join("\n"),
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
      "`spinoml` is the package's main entry. It exports everything of [spinoml/data](" + nodeDocHref("data") + "), [spinoml/models](" + nodeDocHref("models") + ") and [spinoml/charts](" + nodeDocHref("charts") + "), plus the runtime (**SpinoML**) and the error classes. The preprocessing functions are only in [spinoml/preprocessing](" + nodeDocHref("preprocessing") + ").",
      "This Documentation shows each import from its own module (`spinoml/data`, `spinoml/models`…), but `import { Dataset, LogisticRegression } from \"spinoml\"` works the same.",
    ].join("\n\n"),
    example: [`import * as spinoml from "spinoml";`, "", "const dataset = await spinoml.Dataset.tutorial();", 'const result = await new spinoml.LogisticRegression().train("diagnosis", dataset);', "console.log(result.summary);", "console.log(spinoml.SpinoML.version);"].join("\n"),
  }),
  [runtimeNode, errorsNode],
);
