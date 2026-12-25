/** The NodeJS Documentation's `spinoml/data` module (SDK Implementation, Step 14, B). */
import { docHref, nodeDocHref } from "../../ui/pages/docs/reference";
import { ZIP_NOTE, CORRELATION_RESULT, COLUMN, COLUMN_SELECTOR, CSV_OPTIONS, FIX_OPTIONS, FIX_REPORT, LINK, LOAD_OPTIONS, PRINT_OPTIONS, PROFILE, PROFILE_PRINT_OPTIONS, ROW_SELECTION, SPLIT_DATASETS } from "./shared";
import { field, leaf, method, opt, prop, req, returns, section, staticMethod, type ApiItem, type DocNode } from "./model";

const IMPORT_DATASET = `import { Dataset } from "spinoml/data";`;
const IMPORT_SCRIPT = `import { DataScript } from "spinoml/data";`;
const DATA = "data/Dataset";
const SCRIPT = "data/DataScript";

const loadOptions = (summary = "How the file is read: the No-Code Import page's settings (omitted: detected, as No-Code does)") => opt("options", "DatasetLoadOptions", "{}", summary, { children: LOAD_OPTIONS });

// ── Dataset ───────────────────────────────────────────────────────────────

const DATASET_PROPERTIES: ApiItem[] = [
  prop("name", "string", "The dataset's name (the file's name when loaded from a file)"),
  prop("file_name", "string | null", "The file's name (null for a dataset made from text)"),
  prop("path", "string | null", "The file's absolute path (null for text and for the tutorial dataset)"),
  prop("version", "number", "The version: 1 when loaded, +1 for each change of the same handle (setCell, fixData)"),
  prop("fingerprint", "string", "A hash of this version's data"),
  prop("n_rows", "number", "The number of data rows"),
  prop("n_cols", "number", "The number of columns"),
  prop("columns", "DatasetColumn[]", "Each column's name, type, role and missing cells", { children: COLUMN }),
  prop("scan", "Record<string, unknown> | null", "What the import detected and decided (encoding, separator, header, types…); null when the file needs fixing"),
  prop("needs_fixing", '{ stage: "decode" | "commit"; reasons: string[] } | null', "Why the file could not be imported (then use `fixData`); null when it was"),
  prop("loaded_at", "string", "When the data was read (ISO 8601)"),
  prop("exploration_fit", "boolean", "A preprocessing step learned from every row of this dataset's source (no split): fine to explore, not to evaluate a model"),
  prop("target", "string | null", "The target column's name, or null"),
  prop("roles", "Record<string, Role>", "Each column's role, by name"),
  prop("versions", "DatasetVersion[]", "Every version of this handle", { children: [field("version", "number", "The version"), field("fingerprint", "string", "Its fingerprint"), field("made_by", "string | null", 'What made it: null for the import, otherwise the operation (for example "setCell")')] }),
  prop("parent", "Dataset | null", "The dataset this one was made from (a preprocessing step, a script), or null"),
  prop("lineage", "Array<{ name, version, fingerprint, made_by }>", "This dataset and its parents, oldest first: what made each"),
  prop("profile", "DatasetProfile", "The No-Code Profile view's figures for this version (computed once per version)", { children: PROFILE }),
  method("load", "static load(file: string, options?: DatasetLoadOptions): Promise<Dataset>", "Read a CSV, TSV or TXT file", { kind: "static method", href: nodeDocHref(`${DATA}/load`) }),
  method("loadMany", "static loadMany(files: readonly string[], options?: DatasetLoadOptions): Promise<Dataset[]>", "Read several files with the same options", { kind: "static method", href: nodeDocHref(`${DATA}/loadMany`) }),
  method("loadZip", "static loadZip(file: string, options?: DatasetLoadOptions): Promise<Dataset[]>", "Read every table of a ZIP the website downloaded", { kind: "static method", href: nodeDocHref(`${DATA}/loadZip`) }),
  method("fromText", "static fromText(csv_text: string, options?): Promise<Dataset>", "Read CSV text", { kind: "static method", href: nodeDocHref(`${DATA}/fromText`) }),
  method("tutorial", "static tutorial(): Promise<Dataset>", "The tutorial dataset", { kind: "static method", href: nodeDocHref(`${DATA}/tutorial`) }),
  method("correlations", 'correlations(method?: "pearson" | "spearman" | "kendall"): CorrelationResult', "The correlations of the numeric columns", { href: nodeDocHref(`${DATA}/correlations`) }),
  method("setTarget", "setTarget(column: string | number | null): Dataset", "The same data with another target (a new handle)", { href: nodeDocHref(`${DATA}/setTarget`) }),
  method("setRoles", "setRoles(roles: Record<string, Role>): Dataset", "The same data with these column roles (a new handle)", { href: nodeDocHref(`${DATA}/setRoles`) }),
  method("duplicate", "duplicate(name?: string): Dataset", "The same data under another name (a new handle)", { href: nodeDocHref(`${DATA}/duplicate`) }),
  method("rows", "rows(selection?: RowSelection): Array<Record<string, CellValue>>", "The rows as plain objects", { href: nodeDocHref(`${DATA}/rows`) }),
  method("toCsv", "toCsv(file: string, options?: CsvOptions): Promise<string>", "Write the data as CSV", { href: nodeDocHref(`${DATA}/toCsv`) }),
  method("compare", "compare(other: Dataset): SchemaDiffResult", "Compare the columns and row counts of two datasets", { href: nodeDocHref(`${DATA}/compare`) }),
  method("isStale", "isStale(): Promise<boolean>", "Whether the source file changed since it was read", { href: nodeDocHref(`${DATA}/isStale`) }),
  method("reload", "reload(): Promise<Dataset>", "Read the source file again", { href: nodeDocHref(`${DATA}/reload`) }),
  method("toJSON", "toJSON(): Record<string, unknown>", "A plain description of the dataset (name, size, columns, version)", { href: nodeDocHref(`${DATA}/toJSON`) }),
];

const datasetView = (id: string, summary: string, kind: "method" | "static method", body: { intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; example: string }): DocNode =>
  leaf(id, id, summary, () => ({ kind, importCode: IMPORT_DATASET, ...body }));

const datasetNode = section(
  "Dataset",
  "Dataset",
  "A dataset read as the No-Code Import page reads it: columns, types, roles, profile",
  () => ({
    kind: "overview",
    importCode: IMPORT_DATASET,
    intro: [
      "A **Dataset** is a table read from a CSV, TSV or TXT file (or from text) exactly as the No-Code Import page reads it: the same detection of the encoding, separator, header, number format and column types, and the same roles (feature, target, id…).",
      "You get one from **Dataset.load**, **Dataset.loadMany**, **Dataset.fromText** or **Dataset.tutorial**. Every preprocessing function, training and prediction takes one. A Dataset is never changed by a preprocessing step: each step returns a new handle, and **parent** and **lineage** say how it was made.",
      `Its **profile** gives the No-Code Profile view's figures, and **rows**, **toCsv** and \`printDataset\` show or write the data. The same in the No-Code version: [Import Dataset](${docHref("data")}).`,
    ].join("\n\n"),
    example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv", { target: "churned" });`, "console.log(dataset.n_rows, dataset.n_cols);", "console.log(dataset.columns);", "console.log(dataset.profile.summary);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a Dataset, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT_DATASET,
      intro: "`Dataset` has no public constructor: you obtain a Dataset from one of its static methods (**load**, **loadMany**, **fromText**, **tutorial**), or as the result of a preprocessing function, a `DataScript` run, `fixData`, **setTarget**, **setRoles**, **duplicate** or **reload**. Every instance has the properties and methods below.",
      properties: DATASET_PROPERTIES,
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "console.log(dataset.name, dataset.version, dataset.fingerprint);", "console.log(dataset.target, dataset.roles);"].join("\n"),
    })),
    datasetView("load", "Read a CSV, TSV or TXT file as No-Code's Import page does", "static method", {
      intro: "Reads the file and imports it exactly as the No-Code Import page does. The file extension does not matter: a comma, semicolon, tab or pipe separated file is detected. When the file cannot be imported as it is (rows of different lengths, undecodable bytes…), the Dataset is still returned with **needs_fixing** set, and the functions that need its data throw `DatasetNeedsFixingError`: fix it with `fixData`.",
      signature: "static load(file: string, options?: DatasetLoadOptions): Promise<Dataset>;",
      params: [req("file", "string", "The file's path (relative to the current directory, or absolute)"), loadOptions()],
      returns: returns("Promise<Dataset>", "The dataset"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.tsv", { separator: "\\t", target: "churned", id_column: "customer_id" });`, "console.log(dataset.columns);"].join("\n"),
    }),
    datasetView("loadMany", "Read several files with the same options", "static method", {
      intro: "Reads the files one after the other with the same options: useful for a training, a validation and a test file.",
      signature: "static loadMany(files: readonly string[], options?: DatasetLoadOptions): Promise<Dataset[]>;",
      params: [req("files", "readonly string[]", "The files' paths"), loadOptions("How every file is read (the same options for all)")],
      returns: returns("Promise<Dataset[]>", "The datasets, in the order of `files`"),
      example: [IMPORT_DATASET, "", `const [training_dataset, test_dataset] = await Dataset.loadMany(["train.csv", "test.csv"], { target: "churned" });`, "console.log(training_dataset.n_rows, test_dataset.n_rows);"].join("\n"),
    }),
    datasetView("loadZip", "Read every table of a ZIP the website downloaded", "static method", {
      intro: "Reads a ZIP the No-Code website downloaded with several datasets in it (for example Preprocessing's \"Download the 3 new Datasets\", as one ZIP): one Dataset per CSV, TSV or TXT file, in the ZIP's order, each read as **load** reads a file. A ZIP with no table throws `UnsupportedFormatError`.",
      signature: "static loadZip(file: string, options?: DatasetLoadOptions): Promise<Dataset[]>;",
      params: [req("file", "string", "The ZIP's path"), loadOptions("How every table is read (the same options for all)")],
      returns: returns("Promise<Dataset[]>", "The datasets, named after the files in the ZIP"),
      example: [IMPORT_DATASET, "", `const [training_dataset, test_dataset] = await Dataset.loadZip("spinoml_processed-dataset_customers.zip");`, "console.log(training_dataset?.name, test_dataset?.n_rows);"].join("\n"),
    }),
    datasetView("fromText", "Read CSV text (no file)", "static method", {
      intro: "Imports text as if it were a file's content. **file_name** and **path** are then null.",
      signature: "static fromText(csv_text: string, options?: DatasetLoadOptions & { name?: string }): Promise<Dataset>;",
      params: [req("csv_text", "string", "The text, with its header line"), loadOptions("How the text is read, and **name**"), opt("options.name", "string", '"dataset.csv"', "The dataset's name (a non-empty string)")],
      returns: returns("Promise<Dataset>", "The dataset"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.fromText("age,income\\n31,42000\\n45,58000\\n", { name: "small.csv" });`, "console.log(dataset.rows());"].join("\n"),
    }),
    datasetView("tutorial", "The tutorial dataset (Breast Cancer Wisconsin, Diagnostic)", "static method", {
      intro: `The dataset of [Get Started](${nodeDocHref("start")}): 569 rows, 32 columns (an id, the diagnosis \`M\` or \`B\`, and 30 features), shipped in the package. Source: UCI Machine Learning Repository, CC BY 4.0.`,
      signature: "static tutorial(): Promise<Dataset>;",
      params: [],
      returns: returns("Promise<Dataset>", "The tutorial dataset, as No-Code imports it"),
      example: [IMPORT_DATASET, "", "const dataset = await Dataset.tutorial();", "console.log(dataset.n_rows, dataset.target);"].join("\n"),
    }),
    datasetView("correlations", "The correlations of the numeric columns", "method", {
      intro: "The correlation matrix with p-values, as the No-Code Profile view computes it. The profile's correlations are the Pearson ones.",
      signature: 'correlations(method?: "pearson" | "spearman" | "kendall"): CorrelationResult;',
      params: [opt("method", '"pearson" | "spearman" | "kendall"', '"pearson"', "The correlation coefficient")],
      returns: returns("CorrelationResult", "The matrix and its details", { children: CORRELATION_RESULT }),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, `const spearman_correlations = dataset.correlations("spearman");`, "console.log(spearman_correlations.columns, spearman_correlations.matrix);"].join("\n"),
    }),
    datasetView("setTarget", "The same data with another target", "method", {
      intro: 'Returns a new handle on the same data whose target is `column` (its role becomes "target"; the former target becomes a feature). The dataset itself is not changed.',
      signature: "setTarget(column: string | number | null): Dataset;",
      params: [req("column", "string | number | null", "The column's name or 0-based index; null: no target")],
      returns: returns("Dataset", "A new handle"),
      example: [IMPORT_DATASET, "", `const raw_dataset = await Dataset.load("customers.csv");`, `const new_dataset = raw_dataset.setTarget("churned");`, "console.log(new_dataset.target);"].join("\n"),
    }),
    datasetView("setRoles", "The same data with these column roles", "method", {
      intro: "Returns a new handle with these roles; the other columns keep theirs. Roles say how a training uses a column: only `feature` columns are features, `id` columns are kept aside, `group` and `time` columns drive the matching protocols, `weight` weights the rows, `exclude` is ignored.",
      signature: "setRoles(roles: Record<string, Role>): Dataset;",
      params: [req("roles", "Record<string, Role>", "`{ column_name: role }`", { detail: 'Each role is `"feature"`, `"target"`, `"id"`, `"group"`, `"time"`, `"weight"`, `"stratify"` or `"exclude"`. Only one column can be `"target"`, `"weight"`, `"group"`, `"time"` or `"stratify"`.' })],
      returns: returns("Dataset", "A new handle"),
      example: [IMPORT_DATASET, "", `const raw_dataset = await Dataset.load("customers.csv");`, `const new_dataset = raw_dataset.setRoles({ customer_id: "id", region: "group" });`, "console.log(new_dataset.roles);"].join("\n"),
    }),
    datasetView("duplicate", "The same data under another name", "method", {
      intro: "Returns a new handle on the same data with another name.",
      signature: "duplicate(name?: string): Dataset;",
      params: [opt("name", "string", '"<name> (copy)"', "The new name")],
      returns: returns("Dataset", "A new handle"),
      example: [IMPORT_DATASET, "", `const raw_dataset = await Dataset.load("customers.csv");`, `const new_dataset = raw_dataset.duplicate("customers_backup.csv");`, "console.log(new_dataset.name);"].join("\n"),
    }),
    datasetView("rows", "The rows as plain objects", "method", {
      intro: 'Each row is `{ column_name: value }`. Values: Integer and Float as numbers (an Integer beyond ±2^53 as a bigint, to stay exact), Boolean as booleans, Categorical and Text as strings, Date as "YYYY-MM-DD", Datetime as ISO 8601 text, a missing cell as null.',
      signature: "rows(selection?: RowSelection): Array<Record<string, CellValue>>;",
      params: [{ ...ROW_SELECTION, name: "selection" }],
      returns: returns("Array<Record<string, CellValue>>", "The selected rows"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "const first_rows = dataset.rows({ start: 0, stop: 5 });", "const last_row = dataset.rows([-1]);", "console.log(first_rows, last_row);"].join("\n"),
    }),
    datasetView("toCsv", "Write the data as CSV", "method", {
      intro: "Writes the data as No-Code's dataset download does. Writing over the file the dataset was read from throws `OutputCollisionError`.",
      signature: "toCsv(file: string, options?: CsvOptions): Promise<string>;",
      params: [req("file", "string", "The path to write"), opt("options", "CsvOptions", "{}", "How the file is written", { children: CSV_OPTIONS })],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, `const written_path = await dataset.toCsv("customers_semicolon.csv", { separator: ";", decimal: "," });`, "console.log(written_path);"].join("\n"),
    }),
    datasetView("compare", "Compare two datasets' columns and sizes", "method", {
      intro: "Lists the columns found in only one of the datasets, the columns whose type differs, the columns that are the same, and both row counts: useful before predicting on new data.",
      signature: "compare(other: Dataset): SchemaDiffResult;",
      params: [req("other", "Dataset", "The other dataset")],
      returns: returns("SchemaDiffResult", "The differences", {
        children: [field("only_a", "string[]", "Columns only in this dataset"), field("only_b", "string[]", "Columns only in `other`"), field("type_changed", "Array<{ name: string; a: string; b: string }>", "Columns whose type differs"), field("same", "string[]", "Columns with the same name and type"), field("rows_a", "number", "This dataset's rows"), field("rows_b", "number", "`other`'s rows")],
      }),
      example: [IMPORT_DATASET, "", `const training_dataset = await Dataset.load("train.csv");`, `const new_dataset = await Dataset.load("new_customers.csv");`, "const differences = training_dataset.compare(new_dataset);", "console.log(differences.only_a, differences.type_changed);"].join("\n"),
    }),
    datasetView("isStale", "Whether the source file changed since it was read", "method", {
      intro: "Compares the file on disk with the bytes that were read. A dataset made from text, or the tutorial, is never stale.",
      signature: "isStale(): Promise<boolean>;",
      params: [],
      returns: returns("Promise<boolean>", "true when the file changed or disappeared"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "const file_changed = await dataset.isStale();", "console.log(file_changed);"].join("\n"),
    }),
    datasetView("reload", "Read the source file again", "method", {
      intro: "Reads the file again with the same options and returns a new handle (this one is kept as it was).",
      signature: "reload(): Promise<Dataset>;",
      params: [],
      returns: returns("Promise<Dataset>", "A new handle on the file's current content"),
      example: [IMPORT_DATASET, "", `const raw_dataset = await Dataset.load("customers.csv");`, "const new_dataset = (await raw_dataset.isStale()) ? await raw_dataset.reload() : raw_dataset;", "console.log(new_dataset.n_rows);"].join("\n"),
    }),
    datasetView("toJSON", "A plain description of the dataset", "method", {
      intro: "What `JSON.stringify(dataset)` writes: the name, file name, version, fingerprint, number of rows and columns, the columns and **needs_fixing** (not the data).",
      signature: "toJSON(): Record<string, unknown>;",
      params: [],
      returns: returns("Record<string, unknown>", "The description"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "console.log(JSON.stringify(dataset, null, 2));"].join("\n"),
    }),
  ],
);

// ── DataScript ────────────────────────────────────────────────────────────

const STEP_OPTIONS: ApiItem[] = [
  opt("columns", "ColumnSelectorInput", "none for most steps", "The columns the step applies to", { detail: COLUMN_SELECTOR }),
  opt("inputs", "string[]", '["A"]', 'The datasets the step reads, by letter ("A" is the first input, "B" the second…)', { detail: 'Steps that combine datasets (join, concatenate) take two letters, for example `["A", "B"]`.' }),
  opt("fit_on", '"train" | "all"', '"train"', "The rows a step that learns from the data learns from", { detail: '`"train"`: the training part when the script splits (no leakage); `"all"`: every row.' }),
  opt("download_after", "boolean", "false", "Also return the dataset after this step (`step_outputs` of the result)"),
  opt("note", "string", undefined, "A note kept with the step"),
  opt("enabled", "boolean", "true", "false: the step is kept but does not run"),
  opt("...", "unknown", undefined, "The operation's parameters, in snake_case", { detail: "The same names and values as the operation's preprocessing function (for example `scale_minmax` takes **low**, **high** and **clip**)." }),
];

const SCRIPT_OUTPUT: ApiItem[] = [
  field("mode", '"full" | "train_test" | "train_val" | "train_val_test"', "What the script produces: the whole dataset, or its parts"),
  field("percentages", "number[]", "Percent of the rows in each part (default 80 / 20, or 70 / 15 / 15)"),
  field("stratify_by", "string | null | false", "Stratify the split by this column (null: by the target; false: no stratification)"),
  field("seed", "string", 'The split\'s seed (digits; default "0")'),
  field("intermediate", '"same" | "full"', 'The steps\' datasets (**download_after**): split like the final dataset ("same", default) or whole ("full")'),
];

const STEP_VIEW: ApiItem[] = [
  field("index", "number", "The step's 0-based position"),
  field("op_id", "string", 'The operation, for example "scale_minmax"'),
  field("label", "string", "The operation's name"),
  field("columns", "Record<string, unknown>", "Its column selector"),
  field("params", "Record<string, unknown>", "Its parameters (snake_case)"),
  field("fit_on", '"train" | "all"', "The rows it learns from"),
  field("enabled", "boolean", "Whether it runs"),
  field("download_after", "boolean", "Whether its dataset is returned too"),
  field("inputs", "string[]", "The letters of its inputs"),
  field("note", "string | null", "Its note"),
];

const VALIDATION_REPORT: ApiItem[] = [
  field("ok", "boolean", "true when the script can run on these data"),
  field("steps", "Array<{ index, op_id, errors: string[], warnings: string[] }>", "Each step's problems"),
  field("input_errors", "string[]", "With several inputs: what blocks the run (datasets not combined, unknown letters)"),
  field("unmatched_columns", "string[]", "Column names the script uses that the data does not have"),
  field("output_errors", "string[]", "The download section's problems (percentages, split placement)"),
];

const scriptView = (id: string, summary: string, kind: "method" | "static method", body: { intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; example: string }): DocNode =>
  leaf(id, id, summary, () => ({ kind, importCode: IMPORT_SCRIPT, ...body }));

const SCRIPT_RESULT = returns("Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>", "The new dataset; its parts when the script splits; one result per dataset when `data` is a list of datasets run one by one", { children: SPLIT_DATASETS });

const dataScriptNode = section(
  "DataScript",
  "DataScript",
  "A preprocessing script: No-Code's Script Builder, steps and download section",
  () => ({
    kind: "overview",
    importCode: IMPORT_SCRIPT,
    intro: [
      "A **DataScript** is a preprocessing script: an ordered list of steps (each one a preprocessing operation and its settings) and a download section that says what the script produces (the whole dataset, or train / validation / test parts). It is No-Code's Script Builder, and it reads and writes the same script files.",
      "This is the recommended way to preprocess data for a model: when the script splits the data, the split comes first and the steps that learn from the data (a scaler, an imputer…) learn from the training part only, so nothing leaks into the evaluation. Calling the preprocessing functions one by one learns from every row.",
      `Build one with **add**, check it with **validate**, run it with **run** (or \`Data.run\`), and save it with **save**: No-Code opens the file. The same in the No-Code version: [Preprocess Data](${docHref("preprocess")}).`,
    ].join("\n\n"),
    example: [IMPORT_SCRIPT, `import { Dataset } from "spinoml/data";`, "", `const raw_dataset = await Dataset.load("customers.csv", { target: "churned" });`, `const script = new DataScript("Customers");`, `script.add("drop_column_by_index", { index: 1 }).add("scale_minmax", { columns: ["age", "income"], low: 0, high: 1 });`, `script.output = { mode: "train_val", percentages: [80, 20], stratify_by: null };`, "const split_datasets = await script.run(raw_dataset);", "console.log(split_datasets);", `await script.save("customers_script.json");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "Create an empty script, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT_SCRIPT,
      intro: "`new DataScript(name)` creates an empty script (no step; the download section produces the whole dataset). A script can also be read from a file (**DataScript.load**) or from its object (**DataScript.fromObject**).",
      signature: "new DataScript(name?: string);",
      params: [opt("name", "string", '"Script"', "The script's name (a non-empty string)")],
      properties: [
        prop("name", "string", "The script's name"),
        prop("steps", "ReadonlyArray<StepView>", "The steps, in order", { children: STEP_VIEW }),
        prop("output", "ScriptOutput", "The download section: what the script produces (it can be set)", { children: SCRIPT_OUTPUT }),
        staticMethod("load", "static load(file: string): Promise<DataScript>", "Read a script file", { href: nodeDocHref(`${SCRIPT}/load`) }),
        staticMethod("fromObject", "static fromObject(obj: unknown): DataScript", "A script from its JSON object", { href: nodeDocHref(`${SCRIPT}/fromObject`) }),
        method("add", "add(op_id: string, options?): DataScript", "Add a step", { href: nodeDocHref(`${SCRIPT}/add`) }),
        method("remove", "remove(index: number): DataScript", "Remove a step", { href: nodeDocHref(`${SCRIPT}/remove`) }),
        method("move", "move(index: number, by: -1 | 1): DataScript", "Move a step up or down", { href: nodeDocHref(`${SCRIPT}/move`) }),
        method("validate", "validate(data: Dataset | Dataset[]): ValidationReport", "Check the script on these data without running it", { href: nodeDocHref(`${SCRIPT}/validate`) }),
        method("run", "run(data, output_file?, options?): Promise<…>", "Run the script", { href: nodeDocHref(`${SCRIPT}/run`) }),
        method("save", "save(file: string): Promise<string>", "Write the script file", { href: nodeDocHref(`${SCRIPT}/save`) }),
        method("toObject", "toObject(): ScriptFile", "The script file's JSON object", { href: nodeDocHref(`${SCRIPT}/toObject`) }),
      ],
      example: [IMPORT_SCRIPT, "", `const script = new DataScript("Customers");`, "console.log(script.name, script.steps.length, script.output);"].join("\n"),
    })),
    scriptView("load", "Read a script file", "static method", {
      intro: `Reads a script file: No-Code's Download Script, a file written by **save**, or a legacy 1.0 pipeline. An unknown or newer format throws \`UnsupportedFormatError\`; an invalid file throws \`ScriptFormatError\`. ${ZIP_NOTE}`,
      signature: "static load(file: string): Promise<DataScript>;",
      params: [req("file", "string", "The script file's path")],
      returns: returns("Promise<DataScript>", "The script"),
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, "console.log(script.steps);"].join("\n"),
    }),
    scriptView("fromObject", "A script from its JSON object", "static method", {
      intro: "The same as **load**, from the parsed JSON object.",
      signature: "static fromObject(obj: unknown, where?: string): DataScript;",
      params: [req("obj", "unknown", "The script file's object (`JSON.parse` of its text)"), opt("where", "string", '"DataScript.fromObject"', "The name used in error messages")],
      returns: returns("DataScript", "The script"),
      example: [IMPORT_SCRIPT, `import { readFile } from "node:fs/promises";`, "", `const script_object = JSON.parse(await readFile("customers_script.json", "utf8"));`, "const script = DataScript.fromObject(script_object);", "console.log(script.name);"].join("\n"),
    }),
    scriptView("add", "Add a step", "method", {
      intro: `Adds a step at the end: \`op_id\` is the operation's id (each preprocessing function's page names it, for example \`scale_minmax\` for \`scaleMinmax\`), and \`options\` holds the step's settings and the operation's parameters. Unknown parameters and invalid values throw \`OptionError\`. Returns the script, so calls can be chained. The operations: [spinoml/preprocessing](${nodeDocHref("preprocessing")}).`,
      signature: "add(op_id: string, options?: { columns?, inputs?, fit_on?, download_after?, note?, enabled?, [param: string]: unknown }): DataScript;",
      params: [req("op_id", "string", 'The operation\'s id, for example "impute_simple"'), opt("options", "object", "{}", "The step's settings and the operation's parameters", { children: STEP_OPTIONS })],
      returns: returns("DataScript", "The same script (for chaining)"),
      example: [IMPORT_SCRIPT, "", `const script = new DataScript("Customers");`, `script.add("impute_simple", { columns: ["income"], strategy: "median" }).add("scale_standard", { columns: ["age", "income"] });`, "console.log(script.steps.map((step) => step.op_id));"].join("\n"),
    }),
    scriptView("remove", "Remove a step", "method", {
      intro: "Removes the step at `index`. Returns the script.",
      signature: "remove(index: number): DataScript;",
      params: [req("index", "number", "The step's 0-based position")],
      returns: returns("DataScript", "The same script"),
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, "script.remove(0);", "console.log(script.steps.length);"].join("\n"),
    }),
    scriptView("move", "Move a step up or down", "method", {
      intro: "Moves the step at `index` one place earlier (-1) or later (1). Returns the script.",
      signature: "move(index: number, by: -1 | 1): DataScript;",
      params: [req("index", "number", "The step's 0-based position"), req("by", "-1 | 1", "-1: one place earlier; 1: one place later")],
      returns: returns("DataScript", "The same script"),
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, "script.move(1, -1);", "console.log(script.steps.map((step) => step.label));"].join("\n"),
    }),
    scriptView("validate", "Check the script on these data, without running it", "method", {
      intro: "Runs No-Code's checks: each step's settings against the data's columns and types, the inputs, and the download section.",
      signature: "validate(data: Dataset | Dataset[]): ValidationReport;",
      params: [req("data", "Dataset | Dataset[]", "The data the script would run on (several datasets for a script with several inputs)")],
      returns: returns("ValidationReport", "What is wrong, if anything", { children: VALIDATION_REPORT }),
      example: [IMPORT_SCRIPT, `import { Dataset } from "spinoml/data";`, "", `const script = await DataScript.load("customers_script.json");`, `const raw_dataset = await Dataset.load("customers.csv");`, "const validation_report = script.validate(raw_dataset);", "console.log(validation_report.ok, validation_report.unmatched_columns);"].join("\n"),
    }),
    scriptView("run", "Run the script", "method", {
      intro: "Runs the script as No-Code's Run Script does: the split first (when the download section asks for parts), then every step. Several datasets are the script's inputs A, B, C… when it combines them; otherwise each one is run on its own. With `output_file`, the result is also written (the parts as `<name>_train.csv`, `<name>_validation.csv`…). Problems throw `ScriptValidationError`, `ScriptInputError` or `SplitError`.",
      signature: "run(data: Dataset | Dataset[] | string | string[], output_file?: string | string[] | null, options?: RunOptions): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>;",
      params: [
        req("data", "Dataset | Dataset[] | string | string[]", "The data: Datasets, or file paths (read as `Dataset.load` reads them)"),
        opt("output_file", "string | string[] | null", "null", "Where to write the result: a path, a base name for the parts, or one per dataset; null writes nothing"),
        opt("options", "RunOptions", "{}", "How the script runs", {
          children: [opt("until_step", "number", undefined, "Run up to this step (0-based, inclusive)"), opt("confirm_row_order", "boolean", "true", "Order-dependent steps (lag, rolling…) use the rows in file order; false refuses them, as No-Code does before \"The rows are in the right order\" is ticked")],
        }),
      ],
      returns: SCRIPT_RESULT,
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, `const preprocessing_result = await script.run("customers.csv", "customers_prepared.csv");`, "console.log(preprocessing_result);"].join("\n"),
    }),
    scriptView("save", "Write the script file", "method", {
      intro: "Writes the script as No-Code's Download Script does: No-Code's Preprocessing page and **DataScript.load** open it.",
      signature: "save(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT_SCRIPT, "", `const script = new DataScript("Customers");`, `script.add("scale_standard", { columns: ["age"] });`, `const written_path = await script.save("customers_script.json");`, "console.log(written_path);"].join("\n"),
    }),
    scriptView("toObject", "The script file's JSON object", "method", {
      intro: "The object **save** writes.",
      signature: "toObject(): ScriptFile;",
      params: [],
      returns: returns("ScriptFile", "The script file's object (`format`, `version`, the steps and the download section)"),
      example: [IMPORT_SCRIPT, "", `const script = new DataScript("Customers");`, "const script_object = script.toObject();", "console.log(JSON.stringify(script_object));"].join("\n"),
    }),
  ],
);

// ── Data ──────────────────────────────────────────────────────────────────

const dataNode = section(
  "Data",
  "Data",
  "Data.run: run a script (an object, a file or a DataScript) on data",
  () => ({
    kind: "overview",
    importCode: `import { Data } from "spinoml/data";`,
    intro: "**Data** holds one function, **Data.run**: the shortest way to apply a preprocessing script to data. The script can be a `DataScript`, the path of a script file (No-Code's Download Script) or its object, and the data Datasets or file paths.",
    example: [`import { Data } from "spinoml/data";`, "", `const preprocessing_result = await Data.run("customers_script.json", "customers.csv", "customers_prepared.csv");`, "console.log(preprocessing_result);"].join("\n"),
  }),
  [
    leaf("run", "run", "Run a script on data, as No-Code's Run Script does", () => ({
      kind: "method",
      importCode: `import { Data } from "spinoml/data";`,
      intro: `The same as \`DataScript.run\` ([DataScript › run](${nodeDocHref(`${SCRIPT}/run`)})), with the script given in any form. A script file can also be a ZIP the website downloaded.`,
      signature: "Data.run(script: DataScript | string | object, data: Dataset | string | Array<Dataset | string>, output_file?: string | string[] | null): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>;",
      params: [req("script", "DataScript | string | object", "The script: a DataScript, a script file's path, or its object"), req("data", "Dataset | string | Array<Dataset | string>", "The data: Datasets or file paths"), opt("output_file", "string | string[] | null", "null", "Where to write the result (see DataScript › run)")],
      returns: SCRIPT_RESULT,
      example: [`import { Data } from "spinoml/data";`, `import { Dataset } from "spinoml/data";`, "", `const raw_dataset = await Dataset.load("customers.csv");`, `const preprocessing_result = await Data.run("customers_script.json", raw_dataset);`, "console.log(preprocessing_result);"].join("\n"),
    })),
  ],
);

// ── Functions ─────────────────────────────────────────────────────────────

const fn = (id: string, summary: string, body: { importName?: string; intro: string; signature: string; params: ApiItem[]; returns: ApiItem; example: string }): DocNode =>
  leaf(id, id, summary, () => ({ kind: "function", importCode: `import { ${body.importName ?? id} } from "spinoml/data";`, intro: body.intro, signature: body.signature, params: body.params, returns: body.returns, example: body.example }));

const DATA_INPUT = req("data", "string | Dataset", "A Dataset, or the path of a file (read as `Dataset.load` reads it)");

const functions: DocNode[] = [
  fn("fixData", "Fix a file No-Code cannot import as it is (Data › Fix Dataset)", {
    intro: [
      "Finds the file's problems (rows of different lengths, empty or duplicate column names, missing values spelled in several ways, dates, booleans and numbers written in several formats) and applies No-Code's fixes, as Data › Fix Dataset does with \"Add all\". Each fix can be turned off or set in `options`. The fixed table is then imported; when it still cannot be, `FixFailedError` is thrown and nothing is written.",
      "Missing values can be handled through the normal DataScript preprocessing workflow, which provides proper missing-value handling methods. Users should enable dropping empty rows/columns only when they are certain they do not want to use a mathematical imputation or other preprocessing method for those values.",
      `The same in the No-Code version: [Import Dataset](${docHref("data")}).`,
    ].join("\n\n"),
    signature: "function fixData(data: string | Dataset, output_file?: string | null, options?: FixOptions): Promise<FixReport>;",
    params: [DATA_INPUT, opt("output_file", "string | null", "null", "Where to write the fixed file; null writes nothing"), opt("options", "FixOptions", "{}", "Which fixes run, and how", { children: FIX_OPTIONS })],
    returns: returns("Promise<FixReport>", "What was found and done, and the fixed dataset", { children: FIX_REPORT }),
    example: [`import { fixData } from "spinoml/data";`, "", `const fix_report = await fixData("messy_customers.csv", "customers_fixed.csv", { ragged: "pad" });`, "console.log(fix_report.problems_found);", "const fixed_dataset = fix_report.dataset;", "console.log(fixed_dataset.n_rows);", `await fix_report.saveFixScript("customers_fix_script.json");`].join("\n"),
  }),
  fn("describeDataset", "The number of data rows and columns of a file or dataset", {
    intro: "Counts the data rows (the header, skipped rows, comments and the footer excluded) and the columns. With a path, the file is read as `Dataset.load` reads it, with `options`.",
    signature: "function describeDataset(data: string | Dataset, options?: DatasetLoadOptions): Promise<{ rows: number; cols: number }>;",
    params: [DATA_INPUT, loadOptions("How a file is read (with a path only)")],
    returns: returns("Promise<{ rows: number; cols: number }>", "The counts"),
    example: [`import { describeDataset } from "spinoml/data";`, "", `const dataset_size = await describeDataset("customers.csv");`, "console.log(dataset_size.rows, dataset_size.cols);"].join("\n"),
  }),
  fn("checkCell", "The value of one cell", {
    intro: "Reads one cell, as the stored value (`CellValue`, see `Dataset.rows`) or, with `raw`, as written in the file. An index out of range throws `CellIndexError`; an unknown column `ColumnNotFoundError`.",
    signature: "function checkCell(row: number, column: number | string, data: string | Dataset, options?: { raw?: boolean }): Promise<CellValue>;",
    params: [req("row", "number", "The 0-based data row"), req("column", "number | string", "The column's name or 0-based index"), DATA_INPUT, opt("options", "{ raw?: boolean }", "{}", "How the value is read", { children: [opt("raw", "boolean", "false", "The text as written in the file, not the stored value")] })],
    returns: returns("Promise<CellValue>", "The value (null when missing)"),
    example: [`import { checkCell } from "spinoml/data";`, "", `const cell_value = await checkCell(0, "income", "customers.csv");`, `const raw_text = await checkCell(0, "income", "customers.csv", { raw: true });`, "console.log(cell_value, raw_text);"].join("\n"),
  }),
  fn("setCell", "Change one cell", {
    intro: "Changes one cell. With a Dataset, the change makes a new version of the same handle (**version** + 1). With a path, the file itself is rewritten: only that field changes, the rest of the file is kept byte for byte.",
    signature: "function setCell(row: number, column: number | string, value: string, data: string | Dataset): Promise<CellValue>;",
    params: [req("row", "number", "The 0-based data row"), req("column", "number | string", "The column's name or 0-based index"), req("value", "string", "The new value, as it would be written in the file (read with the column's type)"), DATA_INPUT],
    returns: returns("Promise<CellValue>", "The previous value"),
    example: [`import { setCell, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const previous_value = await setCell(3, "income", "52000", dataset);`, "console.log(previous_value, dataset.version);"].join("\n"),
  }),
  fn("printDataset", "Print the data as a table in the terminal", {
    intro: "Prints the rows as a text table (the column types under the header), wrapped into groups of columns when it is wider than the terminal. `formatDataset` returns the same text instead.",
    signature: "function printDataset(dataset: Dataset, options?: PrintDatasetOptions): void;",
    params: [req("dataset", "Dataset", "The dataset"), opt("options", "PrintDatasetOptions", "{}", "What is printed, and how", { children: PRINT_OPTIONS })],
    returns: returns("void", "Nothing: the table is written to `options.output`"),
    example: [`import { printDataset, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `printDataset(dataset, { nb_rows_to_print: 10, cols_to_include: ["age", "income", "churned"] });`].join("\n"),
  }),
  fn("formatDataset", "The data as a text table", {
    intro: "Returns the table `printDataset` prints, as a string.",
    signature: "function formatDataset(dataset: Dataset, options?: PrintDatasetOptions): string;",
    params: [req("dataset", "Dataset", "The dataset"), opt("options", "PrintDatasetOptions", "{}", "What is shown, and how (not **output**)", { children: PRINT_OPTIONS.filter((x) => x.name !== "output") })],
    returns: returns("string", "The table"),
    example: [`import { formatDataset, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, "const table_text = formatDataset(dataset, { start_with_row: -5, nb_rows_to_print: 5 });", "console.log(table_text);"].join("\n"),
  }),
  fn("printProfile", "Print the dataset's profile in the terminal", {
    intro: "Prints the No-Code Profile view's summary, frequencies and missing values. `formatProfile` returns the same text instead.",
    signature: "function printProfile(dataset: Dataset, options?: PrintProfileOptions): void;",
    params: [req("dataset", "Dataset", "The dataset"), opt("options", "PrintProfileOptions", "{}", "What is printed", { children: PROFILE_PRINT_OPTIONS })],
    returns: returns("void", "Nothing: the profile is written to `options.output`"),
    example: [`import { printProfile, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `printProfile(dataset, { sections: ["summary", "missing"] });`].join("\n"),
  }),
  fn("formatProfile", "The dataset's profile as text", {
    intro: "Returns the text `printProfile` prints.",
    signature: "function formatProfile(dataset: Dataset, options?: PrintProfileOptions): string;",
    params: [req("dataset", "Dataset", "The dataset"), opt("options", "PrintProfileOptions", "{}", "What is shown (not **output**)", { children: PROFILE_PRINT_OPTIONS.filter((x) => x.name !== "output") })],
    returns: returns("string", "The profile"),
    example: [`import { formatProfile, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, "const profile_text = formatProfile(dataset);", "console.log(profile_text);"].join("\n"),
  }),
  fn("saveProfile", "Write the profile as No-Code's Profile view downloads it", {
    intro: "Writes the summary as CSV (`.csv`) or the whole profile as JSON (`.json`, a `spinoml-profile` file). Any other extension throws `OptionError`.",
    signature: "function saveProfile(dataset: Dataset, file: string): Promise<string>;",
    params: [req("dataset", "Dataset", "The dataset"), req("file", "string", "The path to write, ending with .csv or .json")],
    returns: returns("Promise<string>", "The path written"),
    example: [`import { saveProfile, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const written_path = await saveProfile(dataset, "customers_profile.json");`, "console.log(written_path);"].join("\n"),
  }),
];

export const dataModule: DocNode = section(
  "data",
  "spinoml/data",
  "Read, fix, inspect and preprocess data with scripts",
  () => ({
    kind: "overview",
    importCode: `import * as data from "spinoml/data";`,
    intro: [
      "`spinoml/data` reads and inspects data, and runs preprocessing scripts: it is No-Code's Data pages (Import, Fix Dataset, Profile, Preprocessing).",
      `- **Dataset**: a table read from a file, with its types, roles and profile.\n- **DataScript** and **Data**: preprocessing scripts (the recommended way to prepare data for a model).\n- **fixData**: fix a file No-Code cannot import as it is.\n- **describeDataset**, **checkCell**, **setCell**: count, read and change cells.\n- **printDataset**, **formatDataset**, **printProfile**, **formatProfile**, **saveProfile**: show and write the data and its profile.`,
      `Everything here is also exported by \`spinoml\`. The preprocessing steps themselves are in [spinoml/preprocessing](${nodeDocHref("preprocessing")}).`,
    ].join("\n\n"),
    example: [`import * as data from "spinoml/data";`, "", `const fix_report = await data.fixData("customers.csv");`, "const dataset = fix_report.dataset;", "data.printDataset(dataset);", "data.printProfile(dataset);"].join("\n"),
  }),
  [datasetNode, dataScriptNode, dataNode, ...functions],
);

export { LINK };
