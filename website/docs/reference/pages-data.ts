/** The Documentation of `spinoml/data`. */
import { docHref } from "../../pages/docs/reference";
import { API, CATEGORY_LABEL } from "./generated";
import { ZIP_NOTE, CORRELATION_RESULT, COLUMN, COLUMN_SELECTOR_DETAIL, COLUMN_SELECTOR_FIELDS, COLUMN_TYPE_VALUES, CSV_OPTIONS, FIX_OPTIONS, FIX_REPORT, LINK, LOAD_OPTIONS, PRINT_OPTIONS, PROFILE, PROFILE_PRINT_OPTIONS, ROLE_VALUES, ROW_SELECTION, SPLIT_DATASETS, PARAMETER_INFO, ROWS_DETAIL } from "./shared";
import { field, leaf, method, opt, prop, req, returns, section, staticMethod, values, type ApiItem, type DocNode, textPage } from "./model";

const IMPORT_DATASET = `import { Dataset } from "spinoml/data";`;
const IMPORT_SCRIPT = `import { DataScript } from "spinoml/data";`;
const DATA = "data/Dataset";
const SCRIPT = "data/DataScript";

const loadOptions = (summary = "How the file is read (omitted: detected)") => opt("options", "DatasetLoadOptions", "{}", summary, { children: LOAD_OPTIONS });

// ── Dataset ───────────────────────────────────────────────────────────────

const DATASET_PROPERTIES: ApiItem[] = [
  prop("name", "string", "The dataset's name (the file's name when loaded from a file)"),
  prop("fileName", "string | null", "The file's name (null for a dataset made from text)"),
  prop("path", "string | null", "The file's absolute path (null for text and for the tutorial dataset)"),
  prop("version", "number", "The version: 1 when loaded, +1 for each change of the same handle (fixData, a script)"),
  prop("fingerprint", "string", "A hash of this version's data"),
  prop("nRows", "number", "The number of data rows"),
  prop("nCols", "number", "The number of columns"),
  prop("columns", "DatasetColumn[]", "Each column's name, type, role and missing cells", { children: COLUMN }),
  prop("scan", "object | null", "What was detected when the file was read; null when the file needs fixing", {
    children: [
      field("resolvedSettings", "object", "The value used for each option of **load**: **encoding**, **separator**, **header**, **decimal**, **thousands**…"),
      field("detections", "object", "What was found by column: **numericAffixes** (currency signs, units) and **booleanTokens** (the words for true and false)"),
      field("inferences", "object[]", "How the type of each column was chosen", {
        children: [
          field("columnName", "string", "The column"),
          field("storedType", "StoredColumnType", "The type chosen", COLUMN_TYPE_VALUES),
          field("inferenceLabel", "string", "The type, in words"),
          field("rule", "string", "The rule that chose it"),
          field("identifierLike", "boolean", "It looks like an identifier"),
          field("overridden", "boolean", "You gave the type yourself"),
          field("numberFormatApplied", "boolean", "Its numbers were written with other marks, or with a unit"),
        ],
      }),
      field("warnings", "string[]", "What to check"),
    ],
  }),
  prop("needsFixing", '{ stage: "decode" | "commit"; reasons: string[] } | null', "Why the file could not become a table: repair it with `fixData`. null when it could", {
    children: [field("stage", '"decode" | "commit"', "Where it stopped", values({ '"decode"': "The text could not be read (its encoding)", '"commit"': "The text was read, but the rows do not make a table" })), field("reasons", "string[]", "The reasons, to show")],
  }),
  prop("warnings", "string[]", "What to check: read them", {
    detail: "For a file: numbers and dates that can be read in two ways, rounded numbers, dates kept as text, columns taken for identifiers.\n\nFor the result of a script or of an operation, also what the steps said: rows removed by a condition, values that became missing, rows without a match.",
  }),
  prop("loadedAt", "string", "When the data was read (ISO 8601)"),
  prop("explorationFit", "boolean", "A preprocessing step learned from every row of this dataset's source (no split): fine to explore, not to evaluate a model"),
  prop("target", "string | null", "The target column's name, or null"),
  prop("roles", "Record<string, Role>", "The role of each column, by name", ROLE_VALUES),
  prop("versions", "DatasetVersion[]", "Every version of this handle", { children: [field("version", "number", "The version"), field("fingerprint", "string", "Its fingerprint"), field("madeBy", "string | null", 'What made it: null for the import, otherwise the operation (for example the name of a script)')] }),
  prop("parent", "Dataset | null", "The dataset this one was made from (a preprocessing step, a script), or null"),
  prop("lineage", "object[]", "This dataset and its parents, the oldest first", {
    children: [field("name", "string", "The dataset's name"), field("version", "number", "Its version"), field("fingerprint", "string", "Its fingerprint"), field("madeBy", "string | null", "What made it; null for a file that was read")],
  }),
  prop("profile", "DatasetProfile", "The summary statistics, frequencies, correlations and missing values of this version (computed once per version)", { children: PROFILE }),
  method("load", "static load(file: string, options?: DatasetLoadOptions): Promise<Dataset>", "Read a CSV, TSV or TXT file", { kind: "static method", href: docHref(`${DATA}/load`) }),
  method("loadMany", "static loadMany(files: readonly string[], options?: DatasetLoadOptions): Promise<Dataset[]>", "Read several files with the same options", { kind: "static method", href: docHref(`${DATA}/loadMany`) }),
  method("loadZip", "static loadZip(file: string, options?: DatasetLoadOptions): Promise<Dataset[]>", "Read every table of a ZIP file", { kind: "static method", href: docHref(`${DATA}/loadZip`) }),
  method("fromText", "static fromText(csvText: string, options?): Promise<Dataset>", "Read CSV text", { kind: "static method", href: docHref(`${DATA}/fromText`) }),
  method("fromBuffer", "static fromBuffer(bytes: Uint8Array | ArrayBuffer, options?): Promise<Dataset>", "Read a CSV file received as bytes (an upload)", { kind: "static method", href: docHref(`${DATA}/fromBuffer`) }),
  method("fromRows", "static fromRows(rows: ReadonlyArray<Row>, options?: RowsOptions): Promise<Dataset>", "Make a dataset from rows in memory", { kind: "static method", href: docHref(`${DATA}/fromRows`) }),
  method("tutorial", "static tutorial(): Promise<Dataset>", "The tutorial dataset", { kind: "static method", href: docHref(`${DATA}/tutorial`) }),
  method("correlations", 'correlations(method?: "pearson" | "spearman" | "kendall"): CorrelationResult', "The correlations of the numeric columns", { href: docHref(`${DATA}/correlations`) }),
  method("setTarget", "setTarget(column: string | number | null): Dataset", "The same data with another target (a new handle)", { href: docHref(`${DATA}/setTarget`) }),
  method("setRoles", "setRoles(roles: Record<string, Role>): Dataset", "The same data with these column roles (a new handle)", { href: docHref(`${DATA}/setRoles`) }),
  method("duplicate", "duplicate(name?: string): Dataset", "The same data under another name (a new handle)", { href: docHref(`${DATA}/duplicate`) }),
  method("rows", "rows(selection?: RowSelection): Array<Record<string, CellValue>>", "The rows as plain objects", { href: docHref(`${DATA}/rows`) }),
  method("toCsv", "toCsv(file: string, options?: CsvOptions): Promise<string>", "Write the data as CSV", { href: docHref(`${DATA}/toCsv`) }),
  method("toCsvText", "toCsvText(options?: CsvOptions): string", "The data as a CSV text", { href: docHref(`${DATA}/toCsvText`) }),
  method("compare", "compare(other: Dataset): SchemaDiffResult", "Compare the columns and row counts of two datasets", { href: docHref(`${DATA}/compare`) }),
  method("isStale", "isStale(): Promise<boolean>", "Whether the source file changed since it was read", { href: docHref(`${DATA}/isStale`) }),
  method("reload", "reload(): Promise<Dataset>", "Read the source file again", { href: docHref(`${DATA}/reload`) }),
  method("toJSON", "toJSON(): Record<string, unknown>", "A plain description of the dataset (name, size, columns, version)", { href: docHref(`${DATA}/toJSON`) }),
];

const datasetView = (id: string, summary: string, kind: "method" | "static method", body: { intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; example: string }): DocNode =>
  leaf(id, id, summary, () => ({ kind, importCode: IMPORT_DATASET, ...body }));

const datasetNode = section(
  "Dataset",
  "Dataset",
  "A table of data: columns, types, roles, profile",
  () => ({
    kind: "overview",
    importCode: IMPORT_DATASET,
    intro: [
      "A `Dataset` is a table read from a CSV, TSV or TXT file, from an upload, from text, or from rows in memory. SpinoML detects the encoding, the separator, the header, the number format and the type of each column, and gives each column a role (feature, target, id…).",
      "You get one from `Dataset.load` (a file), `Dataset.fromBuffer` (an upload), `Dataset.fromRows` (rows from JSON or a database), `Dataset.fromText` or `Dataset.tutorial`. Every preprocessing function, training and prediction takes one. A Dataset is never changed by a preprocessing step: each step returns a new handle, and **parent** and **lineage** say how it was made.",
      `Its **profile** describes the data, and **rows**, **toCsv** and \`printDataset\` show or write the data.`,
    ].join("\n\n"),
    example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv", { target: "churned" });`, "console.log(dataset.nRows, dataset.nCols);", "console.log(dataset.columns);", "console.log(dataset.profile.summary);"].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "How to obtain a Dataset, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT_DATASET,
      intro: "`Dataset` has no public constructor: you obtain a Dataset from one of its static methods (**load**, **loadMany**, **loadZip**, **fromText**, **fromBuffer**, **fromRows**, **tutorial**), or as the result of a preprocessing function, a `DataScript` run, `fixData`, **setTarget**, **setRoles**, **duplicate** or **reload**. Every instance has the properties and methods below.",
      properties: DATASET_PROPERTIES,
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "console.log(dataset.name, dataset.version, dataset.fingerprint);", "console.log(dataset.target, dataset.roles);"].join("\n"),
    })),
    datasetView("load", "Read a CSV, TSV or TXT file", "static method", {
      intro: "Reads the file. The file extension does not matter: a comma, semicolon, tab or pipe separated file is detected. When the file cannot be imported as it is (rows of different lengths, undecodable bytes…), the Dataset is still returned with **needsFixing** set, and the functions that need its data throw `DatasetNeedsFixingError`: fix it with `fixData`.\n\nA file of more than 5 MB is read in a thread of its own: your program keeps answering. A file that needs more memory than there is throws `MemoryLimitError`, and your program keeps running.",
      signature: "static load(file: string, options?: DatasetLoadOptions): Promise<Dataset>;",
      params: [req("file", "string", "The file's path (relative to the current directory, or absolute)"), loadOptions()],
      returns: returns("Promise<Dataset>", "The dataset"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.tsv", { separator: "\\t", target: "churned", idColumn: "customer_id" });`, "console.log(dataset.columns);"].join("\n"),
    }),
    datasetView("loadMany", "Read several files with the same options", "static method", {
      intro: "Reads the files one after the other with the same options: useful for a training, a validation and a test file.",
      signature: "static loadMany(files: readonly string[], options?: DatasetLoadOptions): Promise<Dataset[]>;",
      params: [req("files", "readonly string[]", "The files' paths"), loadOptions("How every file is read (the same options for all)")],
      returns: returns("Promise<Dataset[]>", "The datasets, in the order of **files**"),
      example: [IMPORT_DATASET, "", `const [trainingDataset, testDataset] = await Dataset.loadMany(["train.csv", "test.csv"], { target: "churned" });`, "console.log(trainingDataset.nRows, testDataset.nRows);"].join("\n"),
    }),
    datasetView("loadZip", "Read every table of a ZIP file", "static method", {
      intro: "Reads a ZIP with several tables in it: one Dataset per CSV, TSV or TXT file, in the ZIP's order, each read as **load** reads a file. A ZIP with no table throws `UnsupportedFormatError`.",
      signature: "static loadZip(file: string, options?: DatasetLoadOptions): Promise<Dataset[]>;",
      params: [req("file", "string", "The ZIP's path"), loadOptions("How every table is read (the same options for all)")],
      returns: returns("Promise<Dataset[]>", "The datasets, named after the files in the ZIP"),
      example: [IMPORT_DATASET, "", `const [trainingDataset, testDataset] = await Dataset.loadZip("customers.zip");`, "console.log(trainingDataset?.name, testDataset?.nRows);"].join("\n"),
    }),
    datasetView("fromText", "Read CSV text (no file)", "static method", {
      intro: "Imports text as if it were a file's content. **fileName** and **path** are then null.",
      signature: "static fromText(csvText: string, options?: DatasetLoadOptions & { name?: string }): Promise<Dataset>;",
      params: [req("csvText", "string", "The text, with its header line"), loadOptions("How the text is read, and **name**"), opt("options.name", "string", '"dataset.csv"', "The dataset's name (a non-empty string)")],
      returns: returns("Promise<Dataset>", "The dataset"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.fromText("age,income\\n31,42000\\n45,58000\\n", { name: "small.csv" });`, "console.log(dataset.rows());"].join("\n"),
    }),
    datasetView("fromBuffer", "Read a CSV file received as bytes (an upload)", "static method", {
      intro: "Reads a CSV, TSV or TXT file you hold in memory, such as a file uploaded to your server or downloaded from object storage. The encoding, the separator and the types are detected as **load** detects them. **fileName** and **path** are then null.",
      signature: "static fromBuffer(bytes: Uint8Array | ArrayBuffer, options?: DatasetLoadOptions & { name?: string }): Promise<Dataset>;",
      params: [req("bytes", "Uint8Array | ArrayBuffer", "The file's bytes (a Node.js `Buffer` is a `Uint8Array`)"), loadOptions("How the file is read, and **name**"), opt("options.name", "string", '"dataset.csv"', "The dataset's name (a non-empty string)")],
      returns: returns("Promise<Dataset>", "The dataset"),
      example: [`import { readFile } from "node:fs/promises";`, IMPORT_DATASET, "", `const uploadedBytes = await readFile("customers.csv");`, `const dataset = await Dataset.fromBuffer(uploadedBytes, { name: "customers.csv", target: "churned" });`, "console.log(dataset.nRows, dataset.columns);"].join("\n"),
    }),
    datasetView("fromRows", "Make a dataset from rows in memory", "static method", {
      intro: "Makes a dataset from plain objects, such as the body of a request or the result of a database query. Numbers and booleans keep their type. In a column of strings, the type is detected as in a CSV file: dates, categories, text, and `\"yes\"` / `\"no\"` as booleans. Give **types** to choose the type yourself, for example for a postal code.",
      signature: "static fromRows(rows: ReadonlyArray<Row>, options?: RowsOptions): Promise<Dataset>;",
      params: [
        req("rows", "ReadonlyArray<Row>", "The rows, as plain objects", { detail: ROWS_DETAIL }),
        opt("options", "RowsOptions", "{}", "The name, types and roles", {
          children: [
            opt("name", "string", '"dataset.csv"', "The dataset's name"),
            opt("types", "Record<string, StoredColumnType>", undefined, "The type of some columns, instead of the detected one", { detail: '`{ column_name: type }`, for example `{ zip_code: "Categorical" }`.', ...COLUMN_TYPE_VALUES }),
            opt("roles", "Record<string, Role>", undefined, "The role of some columns, by name", { detail: "`{ column_name: role }`, for example `{ customer_id: \"id\" }`.", ...ROLE_VALUES }),
            opt("target", "string", undefined, 'The target column (its role becomes `"target"`)'),
            opt("idColumn", "string", undefined, 'The identifier column: its role becomes `"id"`'),
          ],
        }),
      ],
      returns: returns("Promise<Dataset>", "The dataset"),
      example: [IMPORT_DATASET, "", "const customerRows = [", `  { age: 31, city: "Paris", zip_code: "75001", churned: false },`, `  { age: 45, city: "Lyon", zip_code: "69002", churned: true },`, "];", `const dataset = await Dataset.fromRows(customerRows, { types: { zip_code: "Categorical" }, target: "churned" });`, "console.log(dataset.columns);"].join("\n"),
    }),
    datasetView("tutorial", "The tutorial dataset (Breast Cancer Wisconsin, Diagnostic)", "static method", {
      intro: `The dataset of [Get Started](${docHref("start")}): 569 rows, 32 columns (an id, the diagnosis \`M\` or \`B\`, and 30 features), shipped in the package. Source: UCI Machine Learning Repository, CC BY 4.0.`,
      signature: "static tutorial(): Promise<Dataset>;",
      params: [],
      returns: returns("Promise<Dataset>", "The tutorial dataset"),
      example: [IMPORT_DATASET, "", "const dataset = await Dataset.tutorial();", "console.log(dataset.name, dataset.nRows);"].join("\n"),
    }),
    datasetView("correlations", "The correlations of the numeric columns", "method", {
      intro: "The correlation matrix with p-values. The profile's correlations are the Pearson ones.",
      signature: 'correlations(method?: "pearson" | "spearman" | "kendall"): CorrelationResult;',
      params: [opt("method", '"pearson" | "spearman" | "kendall"', '"pearson"', "The correlation coefficient", values({ '"pearson"': "How close the points are to a straight line", '"spearman"': "How well one column goes up (or down) with the other, on the ranks: a curve counts too", '"kendall"': "The same idea, by counting the pairs of rows in the same order. For small datasets and many equal values" }))],
      returns: returns("CorrelationResult", "The matrix and its details", { children: CORRELATION_RESULT }),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, `const spearmanCorrelations = dataset.correlations("spearman");`, "console.log(spearmanCorrelations.columns, spearmanCorrelations.matrix);"].join("\n"),
    }),
    datasetView("setTarget", "The same data with another target", "method", {
      intro: 'Returns a new handle on the same data whose target is **column** (its role becomes "target"; the previous target becomes a feature). The dataset itself is not changed.',
      signature: "setTarget(column: string | number | null): Dataset;",
      params: [req("column", "string | number | null", "The column's name or 0-based index; null: no target")],
      returns: returns("Dataset", "A new handle"),
      example: [IMPORT_DATASET, "", `const rawDataset = await Dataset.load("customers.csv");`, `const newDataset = rawDataset.setTarget("churned");`, "console.log(newDataset.target);"].join("\n"),
    }),
    datasetView("setRoles", "The same data with these column roles", "method", {
      intro: "Returns a new handle with these roles; the other columns keep theirs. Roles say how a training uses a column: only `feature` columns are features, `id` columns are kept aside, `group` and `time` columns drive the matching protocols, `weight` weights the rows, `exclude` is ignored.",
      signature: "setRoles(roles: Record<string, Role>): Dataset;",
      params: [req("roles", "Record<string, Role>", "`{ column_name: role }`", ROLE_VALUES)],
      returns: returns("Dataset", "A new handle"),
      example: [IMPORT_DATASET, "", `const rawDataset = await Dataset.load("customers.csv");`, `const newDataset = rawDataset.setRoles({ customer_id: "id", city: "group" });`, "console.log(newDataset.roles);"].join("\n"),
    }),
    datasetView("duplicate", "The same data under another name", "method", {
      intro: "Returns a new handle on the same data with another name.",
      signature: "duplicate(name?: string): Dataset;",
      params: [opt("name", "string", '"<name> (copy)"', "The new name")],
      returns: returns("Dataset", "A new handle"),
      example: [IMPORT_DATASET, "", `const rawDataset = await Dataset.load("customers.csv");`, `const newDataset = rawDataset.duplicate("customers_backup.csv");`, "console.log(newDataset.name);"].join("\n"),
    }),
    datasetView("rows", "The rows as plain objects", "method", {
      intro: 'Each row is `{ column_name: value }`. Values: Integer and Float as numbers (an Integer beyond ±2^53 as text, to stay exact), Boolean as booleans, Categorical and Text as strings, Date as "YYYY-MM-DD", Datetime as ISO 8601 text, a missing cell as null.',
      signature: "rows(selection?: RowSelection): Array<Record<string, CellValue>>;",
      params: [{ ...ROW_SELECTION, name: "selection" }],
      returns: returns("Array<Record<string, CellValue>>", "The selected rows"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "const firstRows = dataset.rows({ start: 0, stop: 5 });", "const lastRow = dataset.rows([-1]);", "console.log(firstRows, lastRow);"].join("\n"),
    }),
    datasetView("toCsv", "Write the data as CSV", "method", {
      intro: "Writes the data. Writing over the file the dataset was read from throws `OutputCollisionError`.",
      signature: "toCsv(file: string, options?: CsvOptions): Promise<string>;",
      params: [req("file", "string", "The path to write"), opt("options", "CsvOptions", "{}", "How the file is written", { children: CSV_OPTIONS })],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, `const writtenPath = await dataset.toCsv("customers_semicolon.csv", { separator: ";", decimal: "," });`, "console.log(writtenPath);"].join("\n"),
    }),
    datasetView("toCsvText", "The data as a CSV text", "method", {
      intro: "Gives the text **toCsv** writes, to send it in a response or store it without a file.",
      signature: "toCsvText(options?: CsvOptions): string;",
      params: [opt("options", "CsvOptions", "{}", "How the text is written", { children: CSV_OPTIONS })],
      returns: returns("string", "The CSV text"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, `const csvText = dataset.toCsvText({ separator: ";" });`, "console.log(csvText.length);"].join("\n"),
    }),
    datasetView("compare", "Compare two datasets' columns and sizes", "method", {
      intro: "Lists the columns found in only one of the datasets, the columns whose type differs, the columns that are the same, and both row counts: useful before predicting on new data.",
      signature: "compare(other: Dataset): SchemaDiffResult;",
      params: [req("other", "Dataset", "The other dataset")],
      returns: returns("SchemaDiffResult", "The differences", {
        children: [field("onlyA", "string[]", "Columns only in this dataset"), field("onlyB", "string[]", "Columns only in `other`"), field("typeChanged", "object[]", "Columns whose type differs", { children: [field("name", "string", "The column"), field("a", "string", "Its type in this dataset"), field("b", "string", "Its type in `other`")] }), field("same", "string[]", "Columns with the same name and type"), field("rowsA", "number", "This dataset's rows"), field("rowsB", "number", "`other`'s rows")],
      }),
      example: [IMPORT_DATASET, "", `const trainingDataset = await Dataset.load("train.csv");`, `const newDataset = await Dataset.load("new_customers.csv");`, "const differences = trainingDataset.compare(newDataset);", "console.log(differences.onlyA, differences.typeChanged);"].join("\n"),
    }),
    datasetView("isStale", "Whether the source file changed since it was read", "method", {
      intro: "Compares the file on disk with the bytes that were read. A dataset made from text, or the tutorial, is never stale.",
      signature: "isStale(): Promise<boolean>;",
      params: [],
      returns: returns("Promise<boolean>", "true when the file changed or disappeared"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "const fileChanged = await dataset.isStale();", "console.log(fileChanged);"].join("\n"),
    }),
    datasetView("reload", "Read the source file again", "method", {
      intro: "Reads the file again with the same options and returns a new handle (this one is kept as it was).",
      signature: "reload(): Promise<Dataset>;",
      params: [],
      returns: returns("Promise<Dataset>", "A new handle on the file's current content"),
      example: [IMPORT_DATASET, "", `const rawDataset = await Dataset.load("customers.csv");`, "const newDataset = (await rawDataset.isStale()) ? await rawDataset.reload() : rawDataset;", "console.log(newDataset.nRows);"].join("\n"),
    }),
    datasetView("toJSON", "A plain description of the dataset", "method", {
      intro: "What `JSON.stringify(dataset)` writes: the name, file name, version, fingerprint, number of rows and columns, the columns and **needsFixing** (not the data).",
      signature: "toJSON(): Record<string, unknown>;",
      params: [],
      returns: returns("Record<string, unknown>", "**name**, **fileName**, **version**, **fingerprint**, **nRows**, **nCols**, **columns** and **needsFixing**: the properties of the same names"),
      example: [IMPORT_DATASET, "", `const dataset = await Dataset.load("customers.csv");`, "console.log(JSON.stringify(dataset, null, 2));"].join("\n"),
    }),
  ],
);

// ── DataScript ────────────────────────────────────────────────────────────

export const STEP_OPTIONS: ApiItem[] = [
  opt("columns", "ColumnSelectorInput", "none for most steps", "The columns the step works on", { detail: COLUMN_SELECTOR_DETAIL, ...values({ '"union"': "Only for `concat_rows`: every column of the datasets", '"intersection"': "Only for `concat_rows`: the columns that all the datasets have" }), children: COLUMN_SELECTOR_FIELDS }),
  opt("inputs", "string[]", '["A"]', "The datasets the step reads, by letter", { detail: 'The first dataset given to **run** is `"A"`, the second `"B"`… A step that combines two datasets (`join`, `concat_rows`) takes two letters: `["A", "B"]`.' }),
  opt("fitOn", '"train" | "all"', '"train"', "The rows that a step learns from (a mean, a list of categories…)", values({ '"train"': "The training rows, when the script or the training splits the data: nothing leaks", '"all"': "Every row" })),
  opt("keepOutput", "boolean", "false", "Also give the dataset after this step, in **stepOutputs** of the result"),
  opt("note", "string", undefined, "A note, kept with the step"),
  opt("enabled", "boolean", "true", "Whether the step runs", values({ true: "It runs", false: "It stays in the script, and does nothing" })),
  opt("[setting]", "unknown", undefined, "The settings of the operation, at the same level", { detail: `They have the names and values of the operation's function: \`scale_minmax\` takes **low**, **high** and **clip**, as \`scaleMinmax\`. [spinoml/preprocessing](${docHref("preprocessing")}) gives them all.` }),
];

export const OUTPUT_MODE_VALUES = values({
  '"full"': "The whole dataset",
  '"train_test"': "A training part and a test part (80 / 20)",
  '"train_val"': "A training part and a validation part (80 / 20)",
  '"train_val_test"': "The three parts (70 / 15 / 15)",
});
export const SCRIPT_OUTPUT: ApiItem[] = [
  req("mode", '"full" | "train_test" | "train_val" | "train_val_test"', "The whole dataset, or its parts", OUTPUT_MODE_VALUES),
  opt("percentages", "number[]", "80 / 20, or 70 / 15 / 15", "The percentage of the rows in each part, in the order of the parts", { detail: "They add up to 100: `[70, 15, 15]`." }),
  opt("stratifyBy", "string | null | false", "false", "Keep the same share of each value of a column in every part", { detail: "- The name of the column.\n- `null`: the target.\n- `false`: the rows are drawn without looking at any column." }),
  opt("seed", "string | number", '"0"', "The seed of the split: digits only"),
  opt("intermediate", '"same" | "full"', '"same"', "What the steps marked **keepOutput** give", values({ '"same"': "Their dataset, split like the final one", '"full"': "Their whole dataset" })),
];

export const STEP_VIEW: ApiItem[] = [
  field("index", "number", "Its position, from 0"),
  field("opId", "string", "Its operation, for example `scale_minmax`"),
  field("label", "string", "The name of the operation, to show"),
  field("columns", "Record<string, unknown>", "The columns it works on", { children: COLUMN_SELECTOR_FIELDS.map(({ required: _r, default: _d, ...x }) => ({ ...x, kind: "field" as const })) }),
  field("params", "Record<string, unknown>", "Its settings, by name"),
  field("fitOn", '"train" | "all"', "The rows it learns from", values({ '"train"': "The training rows", '"all"': "Every row" })),
  field("enabled", "boolean", "Whether it runs"),
  field("keepOutput", "boolean", "Whether its dataset is given too"),
  field("inputs", "string[]", "The letters of the datasets it reads"),
  field("note", "string | null", "Its note"),
];

export const VALIDATION_REPORT: ApiItem[] = [
  field("ok", "boolean", "true: the script can run on these data"),
  field("steps", "object[]", "The problems of each step", { children: [field("index", "number", "The position of the step, from 0"), field("opId", "string", "Its operation"), field("errors", "string[]", "What stops it"), field("warnings", "string[]", "What to know")] }),
  field("inputErrors", "string[]", "With several datasets: what stops the run (datasets that are not combined, unknown letters)"),
  field("unmatchedColumns", "string[]", "The columns that the script names and the data do not have"),
  field("outputErrors", "string[]", "What is wrong in **output** (percentages, split)"),
];

export const RUN_OPTIONS: ApiItem[] = [
  opt("untilStep", "number", "the last step", "Stop after this step (its position, from 0)"),
  opt("confirmRowOrder", "boolean", "true", "Whether the rows are in the right order for the steps that read their neighbours (`lag`, `rolling`…)", values({ true: "They are: the steps use the order of the file", false: "Such a step is refused" })),
  opt("signal", "AbortSignal", undefined, "Stops the run when it is aborted: it then throws `CancelledError`"),
];

export const SCRIPT_FILE: ApiItem[] = [
  field("format", '"spinoml-script"', "The kind of file", values({ '"spinoml-script"': "The only value" })),
  field("formatVersion", '"1.0.0"', "The version of the format", values({ '"1.0.0"': "The only version" })),
  field("id", "string", "An identifier of the script"),
  field("name", "string", "Its name"),
  field("steps", "object[]", "Its steps", {
    children: [
      field("id", "string", "An identifier of the step"),
      field("opId", "string", "Its operation"),
      field("opVersion", "number", "The version of the operation"),
      ...STEP_VIEW.filter((x) => ["columns", "params", "fitOn", "enabled", "keepOutput"].includes(x.name)),
      field("note", "string | undefined", "Its note"),
      field("inputs", "string[] | undefined", "The letters of the datasets it reads"),
    ],
  }),
  field("output", "object | undefined", "What it produces; absent: the whole dataset", { children: SCRIPT_OUTPUT.map(({ required: _r, default: _d, ...x }) => ({ ...x, kind: "field" as const, ...(x.name === "intermediate" ? { type: '"full" | undefined', ...values({ '"full"': "Written only when it is chosen: see `ScriptOutput`" }) } : {}) })) }),
  field("columnNames", "Record<string, string> | undefined", "The names of the columns, by identifier"),
];

const scriptView = (id: string, summary: string, kind: "method" | "static method", body: { intro: string; signature: string; params?: ApiItem[]; returns: ApiItem; example: string }): DocNode =>
  leaf(id, id, summary, () => ({ kind, importCode: IMPORT_SCRIPT, ...body }));

const SCRIPT_RESULT = returns("Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>", "The new dataset; its parts when the script splits; one result per dataset when **data** is a list of datasets run one by one", { children: SPLIT_DATASETS });

const dataScriptNode = section(
  "DataScript",
  "DataScript",
  "A preprocessing script: steps, and what they produce",
  () => ({
    kind: "overview",
    importCode: IMPORT_SCRIPT,
    intro: [
      "A `DataScript` is a preprocessing script: an ordered list of steps (each one a preprocessing operation and its settings) and an **output** that says what the script produces (the whole dataset, or train / validation / test parts).",
      "This is the recommended way to preprocess data for a model: when the script splits the data, the split comes first and the steps that learn from the data (a scaler, an imputer…) learn from the training part only, so nothing leaks into the evaluation. Calling the preprocessing functions one by one learns from every row.",
      `Build one with **add**, check it with **validate**, run it with **run** (or \`Data.run\`), and save it with **save**.`,
    ].join("\n\n"),
    example: [IMPORT_SCRIPT, `import { Dataset } from "spinoml/data";`, "", `const rawDataset = await Dataset.load("customers.csv", { target: "churned" });`, `const script = new DataScript("Customers");`, `script.add("drop_columns", { columns: ["email"] }).add("scale_minmax", { columns: ["age", "income"], low: 0, high: 1 });`, `script.output = { mode: "train_val", percentages: [80, 20], stratifyBy: null };`, "const splitDatasets = await script.run(rawDataset);", "console.log(splitDatasets);", `await script.save("customers_split_script.json");`].join("\n"),
  }),
  [
    leaf("instantiate", "Instantiate", "Create an empty script, and everything it holds", () => ({
      kind: "instantiate",
      importCode: IMPORT_SCRIPT,
      intro: "`new DataScript(name)` creates an empty script (no step; it produces the whole dataset). A script can also be read from a file (`DataScript.load`) or from memory (`DataScript.fromJSON`).",
      signature: "new DataScript(name?: string);",
      params: [opt("name", "string", '"Script"', "The script's name (a non-empty string)")],
      properties: [
        prop("name", "string", "The script's name"),
        prop("steps", "ReadonlyArray<StepView>", "The steps, in order", { children: STEP_VIEW }),
        prop("output", "ScriptOutput", "What the script produces (it can be set)", { children: SCRIPT_OUTPUT }),
        staticMethod("load", "static load(file: string): Promise<DataScript>", "Read a script file", { href: docHref(`${SCRIPT}/load`) }),
        staticMethod("fromJSON", "static fromJSON(value: unknown): Promise<DataScript>", "A script from memory", { href: docHref(`${SCRIPT}/fromJSON`) }),
        method("add", "add(opId: string, options?): DataScript", "Add a step", { href: docHref(`${SCRIPT}/add`) }),
        method("remove", "remove(index: number): DataScript", "Remove a step", { href: docHref(`${SCRIPT}/remove`) }),
        method("move", "move(index: number, by: -1 | 1): DataScript", "Move a step up or down", { href: docHref(`${SCRIPT}/move`) }),
        method("validate", "validate(data: Dataset | Dataset[]): ValidationReport", "Check the script on these data without running it", { href: docHref(`${SCRIPT}/validate`) }),
        method("run", "run(data, outputFile?, options?): Promise<…>", "Run the script", { href: docHref(`${SCRIPT}/run`) }),
        method("save", "save(file: string): Promise<string>", "Write the script file", { href: docHref(`${SCRIPT}/save`) }),
        method("toJSON", "toJSON(): ScriptFile", "The script file's JSON object", { href: docHref(`${SCRIPT}/toJSON`) }),
      ],
      example: [IMPORT_SCRIPT, "", `const script = new DataScript("Customers");`, "console.log(script.name, script.steps.length, script.output);"].join("\n"),
    })),
    scriptView("load", "Read a script file", "static method", {
      intro: `Reads a script file written by **save**. An unknown or newer format throws \`UnsupportedFormatError\`; an invalid file throws \`ScriptFormatError\`. ${ZIP_NOTE}`,
      signature: "static load(file: string): Promise<DataScript>;",
      params: [req("file", "string", "The script file's path")],
      returns: returns("Promise<DataScript>", "The script"),
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, "console.log(script.steps);"].join("\n"),
    }),
    scriptView("fromJSON", "A script from memory", "static method", {
      intro: "The same as **load**, for a script kept in a database or received by an API.",
      signature: "static fromJSON(value: unknown): Promise<DataScript>;",
      params: [req("value", "unknown", "The script's JSON object, its text, or the file's bytes")],
      returns: returns("Promise<DataScript>", "The script"),
      example: [IMPORT_SCRIPT, "", `const storedText = JSON.stringify(new DataScript("Customers").add("drop_duplicates"));`, "const script = await DataScript.fromJSON(storedText);", "console.log(script.name);"].join("\n"),
    }),
    scriptView("add", "Add a step", "method", {
      intro: `Adds a step at the end: **opId** is the operation's id (each preprocessing function's page names it, for example \`scale_minmax\` for \`scaleMinmax\`), and **options** holds the step's settings and the operation's parameters. Unknown parameters and invalid values throw \`OptionError\`. Returns the script, so calls can be chained. The operations: [spinoml/preprocessing](${docHref("preprocessing")}).`,
      signature: "add(opId: string, options?: { columns?, inputs?, fitOn?, keepOutput?, note?, enabled?, [param: string]: unknown }): DataScript;",
      params: [req("opId", "string", 'The operation\'s id, for example "impute_simple"'), opt("options", "object", "{}", "The step's settings and the operation's parameters", { children: STEP_OPTIONS })],
      returns: returns("DataScript", "The same script (for chaining)"),
      example: [IMPORT_SCRIPT, "", `const script = new DataScript("Customers");`, `script.add("impute_simple", { columns: ["income"], strategy: "median" }).add("scale_standard", { columns: ["age", "income"] });`, "console.log(script.steps.map((step) => step.opId));"].join("\n"),
    }),
    scriptView("remove", "Remove a step", "method", {
      intro: "Removes the step at **index**. Returns the script.",
      signature: "remove(index: number): DataScript;",
      params: [req("index", "number", "The step's 0-based position")],
      returns: returns("DataScript", "The same script"),
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, "script.remove(0);", "console.log(script.steps.length);"].join("\n"),
    }),
    scriptView("move", "Move a step up or down", "method", {
      intro: "Moves the step at **index** one place earlier (-1) or later (1). Returns the script.",
      signature: "move(index: number, by: -1 | 1): DataScript;",
      params: [req("index", "number", "The step's 0-based position"), req("by", "-1 | 1", "Which way", values({ "-1": "One place earlier", "1": "One place later" }))],
      returns: returns("DataScript", "The same script"),
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, "script.move(1, -1);", "console.log(script.steps.map((step) => step.label));"].join("\n"),
    }),
    scriptView("validate", "Check the script on these data, without running it", "method", {
      intro: "Checks each step's settings against the data's columns and types, the inputs, and the **output**.",
      signature: "validate(data: Dataset | Dataset[]): ValidationReport;",
      params: [req("data", "Dataset | Dataset[]", "The data the script would run on (several datasets for a script with several inputs)")],
      returns: returns("ValidationReport", "What is wrong, if anything", { children: VALIDATION_REPORT }),
      example: [IMPORT_SCRIPT, `import { Dataset } from "spinoml/data";`, "", `const script = await DataScript.load("customers_script.json");`, `const rawDataset = await Dataset.load("customers.csv");`, "const validationReport = script.validate(rawDataset);", "console.log(validationReport.ok, validationReport.unmatchedColumns);"].join("\n"),
    }),
    scriptView("run", "Run the script", "method", {
      intro: "Runs the script: the split first (when **output** asks for parts), then every step. Several datasets are the script's inputs A, B, C… when it combines them; otherwise each one is run on its own. With **outputFile**, the result is also written (the parts as `<name>_train.csv`, `<name>_validation.csv`…). Problems throw `ScriptValidationError`, `ScriptInputError` or `SplitError`.\n\nRun a script on the data of a training, never on new rows to predict: its steps would learn new values from them. The trained model prepares them itself.",
      signature: "run(data: Dataset | Dataset[] | string | string[], outputFile?: string | string[] | null, options?: RunOptions): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>;",
      params: [
        req("data", "Dataset | Dataset[] | string | string[]", "The data: Datasets, or file paths (read as `Dataset.load` reads them)"),
        opt("outputFile", "string | string[] | null", "null", "Where to write the result: a path, a base name for the parts, or one per dataset; null writes nothing"),
        opt("options", "RunOptions", "{}", "How the script runs", {
          children: RUN_OPTIONS,
        }),
      ],
      returns: SCRIPT_RESULT,
      example: [IMPORT_SCRIPT, "", `const script = await DataScript.load("customers_script.json");`, `const preprocessingResult = await script.run("customers.csv", "customers_prepared.csv");`, "console.log(preprocessingResult);"].join("\n"),
    }),
    scriptView("save", "Write the script file", "method", {
      intro: "Writes the script as a JSON file, which `DataScript.load` reads.",
      signature: "save(file: string): Promise<string>;",
      params: [req("file", "string", "The path to write")],
      returns: returns("Promise<string>", "The path written"),
      example: [IMPORT_SCRIPT, "", 'const script = new DataScript("Customers")', '  .add("keep_columns", { columns: ["age", "income", "city", "churned"] })', '  .add("impute_simple", { columns: ["income"], strategy: "median" })', '  .add("one_hot", { columns: ["city"] })', '  .add("scale_standard", { columns: ["age", "income"] });', `const writtenPath = await script.save("customers_script.json");`, "console.log(writtenPath);"].join("\n"),
    }),
    scriptView("toJSON", "The script file's JSON object", "method", {
      intro: "The object **save** writes.",
      signature: "toJSON(): ScriptFile;",
      params: [],
      returns: returns("ScriptFile", "The object of the file", { children: SCRIPT_FILE }),
      example: [IMPORT_SCRIPT, "", `const script = new DataScript("Customers");`, "const scriptObject = script.toJSON();", "console.log(JSON.stringify(scriptObject));"].join("\n"),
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
    intro: "`Data` holds one function, `Data.run`: the shortest way to apply a preprocessing script to data. The script can be a `DataScript`, the path of a script file or its object, and the data Datasets or file paths.",
    example: [`import { Data } from "spinoml/data";`, "", `const preprocessingResult = await Data.run("customers_script.json", "customers.csv", "customers_prepared.csv");`, "console.log(preprocessingResult);"].join("\n"),
  }),
  [
    leaf("run", "run", "Run a script on data", () => ({
      kind: "method",
      importCode: `import { Data } from "spinoml/data";`,
      intro: `The same as \`DataScript.run\` ([DataScript › run](${docHref(`${SCRIPT}/run`)})), with the script given in any form.`,
      signature: "Data.run(script: DataScript | string | object, data: Dataset | string | Array<Dataset | string>, outputFile?: string | string[] | null): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>;",
      params: [req("script", "DataScript | string | object", "The script: a DataScript, a script file's path, or its object"), req("data", "Dataset | string | Array<Dataset | string>", "The data: Datasets or file paths"), opt("outputFile", "string | string[] | null", "null", "Where to write the result (see DataScript › run)")],
      returns: SCRIPT_RESULT,
      example: [`import { Data } from "spinoml/data";`, `import { Dataset } from "spinoml/data";`, "", `const rawDataset = await Dataset.load("customers.csv");`, `const preprocessingResult = await Data.run("customers_script.json", rawDataset);`, "console.log(preprocessingResult);"].join("\n"),
    })),
  ],
);

// ── Functions ─────────────────────────────────────────────────────────────

const CATEGORY_VALUES = values(Object.fromEntries(API.categories.map((c) => [`"${c.id}"`, `${CATEGORY_LABEL[c.id]}: ${c.ops.map((o) => `\`${o.id}\``).join(", ")}`])));

const fn = (id: string, summary: string, body: { importName?: string; intro: string; signature: string; params: ApiItem[]; returns: ApiItem; example: string }): DocNode =>
  leaf(id, id, summary, () => ({ kind: "function", importCode: `import { ${body.importName ?? id} } from "spinoml/data";`, intro: body.intro, signature: body.signature, params: body.params, returns: body.returns, example: body.example }));

const DATA_INPUT = req("data", "string | Dataset", "A Dataset, or the path of a file (read as `Dataset.load` reads it)");

const functions: DocNode[] = [
  fn("fixData", "Fix a file that cannot be read as it is", {
    intro: [
      "Finds the errors of a file and repairs them, so that its preprocessing can start. `fixData(\"input.csv\", \"output.csv\")` is enough: each error has a default repair. Each repair can also be set, for the whole table or for one column, or left out with `ignore`. The [tutorial](#/tutorials/fix-data) shows both.",
      "### The errors, in the order of the repairs\n\nGive a value with the parameter that has the name of the error.",
      [
        "| Error | Example | What is done by default | What you can give | If you ignore it |",
        "|---|---|---|---|---|",
        "| `title` | A line `Sales 2024` above the names | The lines above the names are removed, and written in the notes | The number of lines to remove: `2` | The first line gives the names: the file often can't be read |",
        "| `rows` | A row with 4 fields for 3 columns | Extra fields are joined into the last column; short rows are completed with missing values | `\"pad\"`, `\"drop\"` or `\"join\"` | The file can't be read: `FixFailedError` |",
        "| `names` | No name, or `price` twice | `column_3`, `price_2` | Nothing: only `ignore` | The names are still made different: a table can't have two columns with one name |",
        "| `missing` | `NA`, `null`, `?` | The cell becomes missing | The words: `[\"NA\", \"unknown\"]` | The words stay, and a column of numbers with such words stays a text |",
        "| `numbers` | `$1,234.50`, `1.234,56 €`, `45%` | Plain numbers. The marks are found in the column, then in the rest of the file. A cell that is not a number becomes missing, with a note | `{ decimal: \",\", thousands: \".\" }` | The column stays a text |",
        "| `units` | `3 kg` and `5 lb` in one column | Not repaired: the column stays a text, and the report gives the parameter to write. With one unit only, `3 kg` is 3 | `\"kg\"`, `[\"kg\", \"cm\"]` or `{ kg: 1, lb: 0.4536 }` | The column stays a text |",
        "| `dates` | `31/12/2024` and `2024-01-05` | Every date is written `2024-12-31` | A format: `\"MM/DD/YYYY\"` | The column stays a text |",
        "| `booleans` | `yes`, `No` and `TRUE` in one column | true and false | The words: `{ trueTokens: [\"active\"], falseTokens: [\"closed\"] }` | The column stays a text |",
      ].join("\n"),
      "### Day or month first?\n\n`03/25/2024` reads in one way only, `03/04/2024` in two. In this order: what the other dates of the column show; what the other columns of dates show; and if nothing does, the month is the number beside the year. `03/04/2024` is then 3 April, `2024/03/04` is 4 March, and `03/2024/04`, with the year in the middle, is 3 April. The report marks these columns **toCheck**, and says what to give if the other reading is right.",
      "### What is not done here\n\nRows and columns that are empty stay, and so do missing values. They are for the preprocessing: [dropRowsMissing](#/docs/preprocessing/missing/dropRowsMissing), [dropColumns](#/docs/preprocessing/featureSelection/dropColumns), [imputeSimple](#/docs/preprocessing/missing/imputeSimple).",
      "### After the repair\n\nA model trained on the fixed dataset remembers how the file was written. **predict** reads a new file with the same marks for numbers, dates and missing values, and refuses one in another unit. For the other errors, repair the new file with the same steps (**steps**), and give its dataset to **predict**.",
      "The fixed file is a CSV file in UTF-8, with commas between the columns and points in the numbers. A column whose words already mean true and false, such as `oui` and `non`, is read as such and keeps its words: to write true and false, give them with **booleans**.\n\nThe input file is never changed. When the table still can't be read after the repairs, `FixFailedError` is thrown and nothing is written.",
    ].join("\n\n"),
    signature: "function fixData(data: string | Dataset, outputFile?: string | null, options?: FixOptions): Promise<FixReport>;",
    params: [DATA_INPUT, opt("outputFile", "string | null", "null", "Where to write the fixed file; null writes nothing"), opt("options", "FixOptions", "{}", "What to do with each error", { children: FIX_OPTIONS })],
    returns: returns("Promise<FixReport>", "What was found and done, and the fixed dataset", { children: FIX_REPORT }),
    example: [`import { fixData } from "spinoml/data";`, "", `const fixReport = await fixData("messy_customers.csv", "customers_fixed.csv");`, "console.log(fixReport.problemsFound);", "const fixedDataset = fixReport.dataset;", "console.log(fixedDataset.nRows);", `await fixReport.saveFixScript("customers_fix_script.json");`].join("\n"),
  }),
  fn("listOperations", "The preprocessing operations, by category", {
    intro: "Gives the 54 operations, or those of one category, with what each does.",
    signature: "function listOperations(category?: string): OperationSummary[];",
    params: [opt("category", "string", undefined, "Only the operations of this category. Without it: every operation", CATEGORY_VALUES)],
    returns: returns("OperationSummary[]", "The operations", { children: [field("opId, label", "string", "The operation"), field("category", "string", "Its category", CATEGORY_VALUES), field("categoryLabel", "string", "The name of the category, to show"), field("summary", "string", "What it does")] }),
    example: [`import { listOperations } from "spinoml/data";`, "", `const scalingOperations = listOperations("scaling");`, "console.log(scalingOperations.map((operation) => operation.label));"].join("\n"),
  }),
  fn("describeOperation", "An operation and its settings, described as plain JSON", {
    intro: "Gives what an operation does, the columns it takes and every setting with its type, default, limits, choices and help text: build a settings form in your own interface from it.",
    signature: "function describeOperation(opId: string): OperationInfo;",
    params: [req("opId", "string", "The operation's id")],
    returns: returns("OperationInfo", "The description", {
      children: [
        field("opId, label, category, categoryLabel, summary", "string", "As `listOperations` gives them"),
        field("formula, reference, notes", "string | null", "Its formula, what it was tested against, and what to know"),
        field("kind", '"stateless" | "fitted" | "split"', "How it works", values({ '"stateless"': "It learns nothing: each row is changed by itself", '"fitted"': "It learns from the data (a mean, a list of categories…)", '"split"': "It splits the rows" })),
        field("trainingOnly", "boolean", "true: used only on the training data, and skipped on new rows"), field("beforeSplitOnly", "boolean", "true: refused after a split"),
        field("columns", "object | null", "The columns it takes; null when it has no **columns** option", { children: [field("min", "number", "The smallest number of columns"), field("max", "number | null", "The largest number; null: no limit"), field("types", "string[] | null", "The types it accepts; null: every type")] }),
        field("parameters", "ParameterInfo[]", "Its settings", { children: PARAMETER_INFO }),
      ],
    }),
    example: [`import { describeOperation } from "spinoml/data";`, "", `const operationInfo = describeOperation("impute_knn");`, "for (const parameter of operationInfo.parameters) console.log(parameter.label, parameter.default, parameter.help);"].join("\n"),
  }),
  fn("describeDataset", "A file or dataset at a glance: its size, columns and what to check", {
    intro: "Gives the number of rows and columns and, for each column, its type, role, missing cells and first values, as plain JSON: show it before anything else, or give it to an assistant. With a path, the file is read as `Dataset.load` reads it, with **options**. A file that must be fixed first is described too: **needsFixing** says why.",
    signature: "function describeDataset(data: string | Dataset, options?: DatasetLoadOptions): Promise<DatasetDescription>;",
    params: [DATA_INPUT, loadOptions("How a file is read (with a path only)")],
    returns: returns("Promise<DatasetDescription>", "The description", {
      children: [
        field("rows", "number", "The data rows (the header, skipped rows, comments and the footer excluded)"),
        field("cols", "number", "The columns"),
        field("columns", "object[]", "The columns", { children: [field("name", "string", "The column's name"), field("type", "string", "Its type", COLUMN_TYPE_VALUES), field("role", "string", "Its role", ROLE_VALUES), field("missing", "number", "Its missing cells"), field("unique", "number", "Its number of different values"), field("examples", "CellValue[]", "Its first three values")] }),
        field("warnings", "string[]", "What to check (as `dataset.warnings`)"),
        field("needsFixing", "string[] | null", "Why the file must be fixed with `fixData` first; null when it can be used"),
      ],
    }),
    example: [`import { describeDataset } from "spinoml/data";`, "", `const description = await describeDataset("customers.csv");`, "console.log(description.rows, description.cols);", "console.table(description.columns);"].join("\n"),
  }),
  fn("printDataset", "Print the data as a table in the terminal", {
    intro: "Prints the rows as a text table (the column types under the header), wrapped into groups of columns when it is wider than the terminal. `formatDataset` returns the same text instead.",
    signature: "function printDataset(dataset: Dataset, options?: PrintDatasetOptions): void;",
    params: [req("dataset", "Dataset", "The dataset"), opt("options", "PrintDatasetOptions", "{}", "What is printed, and how", { children: PRINT_OPTIONS })],
    returns: returns("void", "Nothing: the table is written to `options.output`"),
    example: [`import { printDataset, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `printDataset(dataset, { rows: 10, include: ["age", "income", "churned"] });`].join("\n"),
  }),
  fn("formatDataset", "The data as a text table", {
    intro: "Returns the table `printDataset` prints, as a string.",
    signature: "function formatDataset(dataset: Dataset, options?: PrintDatasetOptions): string;",
    params: [req("dataset", "Dataset", "The dataset"), opt("options", "PrintDatasetOptions", "{}", "What is shown, and how (not **output**)", { children: PRINT_OPTIONS.filter((x) => x.name !== "output") })],
    returns: returns("string", "The table"),
    example: [`import { formatDataset, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, "const tableText = formatDataset(dataset, { start: -5, rows: 5 });", "console.log(tableText);"].join("\n"),
  }),
  fn("printProfile", "Print the dataset's profile in the terminal", {
    intro: "Prints the profile's summary, frequencies and missing values. `formatProfile` returns the same text instead.",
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
    example: [`import { formatProfile, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, "const profileText = formatProfile(dataset);", "console.log(profileText);"].join("\n"),
  }),
  fn("exportProfile", "The profile file's text", {
    intro: "Gives the text `saveProfile` writes, to send or store it without a file.",
    signature: "function exportProfile(dataset: Dataset, format: \"csv\" | \"json\"): string;",
    params: [req("dataset", "Dataset", "The dataset"), req("format", '"csv" | "json"', "What to give", values({ '"csv"': "The statistics of each column (**summary**), as CSV", '"json"': "The whole profile, as JSON" }))],
    returns: returns("string", "The text"),
    example: [`import { exportProfile, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const profileText = exportProfile(dataset, "csv");`, "console.log(profileText);"].join("\n"),
  }),
  fn("saveProfile", "Write the profile", {
    intro: "Writes the summary as CSV (`.csv`) or the whole profile as JSON (`.json`, a `spinoml-profile` file). Any other extension throws `OptionError`.",
    signature: "function saveProfile(dataset: Dataset, file: string): Promise<string>;",
    params: [req("dataset", "Dataset", "The dataset"), req("file", "string", "The path to write, ending with .csv or .json")],
    returns: returns("Promise<string>", "The path written"),
    example: [`import { saveProfile, Dataset } from "spinoml/data";`, "", `const dataset = await Dataset.load("customers.csv");`, `const writtenPath = await saveProfile(dataset, "customers_profile.json");`, "console.log(writtenPath);"].join("\n"),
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
      "`spinoml/data` reads and inspects data, and runs preprocessing scripts.",
      `- \`Dataset\`: a table read from a file, with its types, roles and profile.\n- \`DataScript\` and \`Data\`: preprocessing scripts (the recommended way to prepare data for a model).\n- \`fixData\`: fix a file that cannot be read as it is.\n- \`describeDataset\`: a file at a glance: its size, its columns and what to check.\n- \`printDataset\`, \`formatDataset\`, \`printProfile\`, \`formatProfile\`, \`saveProfile\`: show and write the data and its profile.`,
      `Two pages explain the ideas: [Reading files](${docHref("data/files")}) and [Preparing data for a model](${docHref("data/preparation")}).`,
      `Everything here is also exported by \`spinoml\`. The preprocessing steps themselves are in [spinoml/preprocessing](${docHref("preprocessing")}).`,
    ].join("\n\n"),
    example: [`import * as data from "spinoml/data";`, "", `const fixReport = await data.fixData("customers.csv");`, "const dataset = fixReport.dataset;", "data.printDataset(dataset);", "data.printProfile(dataset);"].join("\n"),
  }),
  [
    textPage("files", "Reading files", "What is detected in a file, what to check, and how to fix a file that cannot be read", "data-files"),
    textPage("preparation", "Preparing data for a model", "Scripts, the split that comes first, several datasets, and reusing a script", "data-preparation"),
    datasetNode, dataScriptNode, dataNode, ...functions,
  ],
);

export { LINK };
