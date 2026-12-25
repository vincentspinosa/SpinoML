/**
 * Items shared by several NodeJS Documentation views: option objects and results that more than
 * one function takes or returns.
 */
import { nodeDocHref } from "../../ui/pages/docs/reference";
import { field, opt, type ApiItem } from "./model";

const ROLES = '`"feature"`, `"target"`, `"id"`, `"group"`, `"time"`, `"weight"`, `"stratify"` or `"exclude"`';

/** `Dataset.load` options (each one is a setting of the No-Code Import page). */
export const LOAD_OPTIONS: ApiItem[] = [
  opt("encoding", '"auto" | ImportEncoding', '"auto"', "The file's character encoding", { detail: '`"auto"` detects it. Otherwise one of the Import page\'s encodings, such as `"utf-8"`, `"utf-8-bom"`, `"utf-16le"`, `"utf-16be"`, `"iso-8859-1"` or `"windows-1252"`.' }),
  opt("separator", '"auto" | string', '"auto"', "The field separator", { detail: '`"auto"` detects it (comma, semicolon, tab, pipe…). Give one character to force it, for example `"\\t"` for a TSV file.' }),
  opt("quote_char", "string", '"\\""', "The character that quotes a field", { detail: "One character." }),
  opt("escape_char", "string", '"\\""', "The character that escapes a quote inside a quoted field", { detail: "One character." }),
  opt("header", '"auto" | "present" | "absent" | boolean', '"auto"', "Whether the first row holds the column names", { detail: "`true` is `\"present\"`, `false` is `\"absent\"` (the columns are then named column_1, column_2…)." }),
  opt("skip_rows", "number", "0", "Rows skipped at the top of the file, before the header", { detail: "A whole number ≥ 0." }),
  opt("skip_footer_rows", "number", "0", "Rows skipped at the end of the file", { detail: "A whole number ≥ 0." }),
  opt("comment_prefix", "string | null", "null", "Lines starting with this text are ignored", { detail: "`null` or `\"\"`: no comment lines." }),
  opt("trim", "boolean", "true", "Remove the spaces around every field"),
  opt("decimal", '"auto" | "." | ","', '"auto"', "The decimal mark of the numbers"),
  opt("thousands", '"auto" | ThousandsSeparator', '"auto"', "The thousands separator of the numbers", { detail: 'One of `","`, `"."`, `" "`, `"\'"`, or `null` (none).' }),
  opt("missing_tokens", "string[]", '["", "NA", "N/A", "NaN", "nan", "null", "-", "?"]', "The spellings read as a missing value, in every column", { detail: 'An array of strings, for example `["", "NA", "?"]`.' }),
  opt("column_missing_tokens", "Record<string, string[]>", undefined, "Spellings read as missing, per column", { detail: '`{ column_name: [spellings] }`, for example `{ age: ["-1"] }`.' }),
  opt("boolean_tokens", '"auto" | BooleanTokens', '"auto"', "The words read as true and false", { detail: '`{ true_tokens: string[], false_tokens: string[] }`, for example `{ true_tokens: ["yes"], false_tokens: ["no"] }`.' }),
  opt("column_boolean_tokens", "Record<string, BooleanTokens>", undefined, "The true and false words, per column", { detail: "`{ column_name: { true_tokens, false_tokens } }`." }),
  opt("numeric_affixes", '"auto" | "off" | Record<string, NumericAffix>', '"auto"', "Currency signs, percent signs and units around numbers", { detail: '`"auto"` detects them, `"off"` reads such columns as text, or give them per column.' }),
  opt("date_format", "DateFormatId", '"YYYY-MM-DD"', "The date format of the date columns", { detail: 'One of `"YYYY-MM-DD"`, `"YYYY/MM/DD"`, `"DD/MM/YYYY"`, `"MM/DD/YYYY"`, `"DD-MM-YYYY"` or `"MM-DD-YYYY"`.' }),
  opt("column_date_formats", "Record<string, DateFormatId>", undefined, "The date format, per column", { detail: '`{ column_name: format_id }`.' }),
  opt("columns", "ColumnTypeOption[]", undefined, "The type of some columns, instead of the detected one", {
    detail: "An array of objects, one per column.",
    children: [
      field("name", "string", "The column's name (required)"),
      field("type", "StoredColumnType", 'The type (required): `"Integer"`, `"Float"`, `"Boolean"`, `"Categorical"`, `"Text"`, `"Date"` or `"Datetime"`'),
      field("convert_failures_to_missing", "boolean", "Values that cannot be converted become missing (optional; otherwise the load fails and lists the rows)"),
    ],
  }),
  opt("ragged_policy", '"pad_missing" | "reject"', '"pad_missing"', "Rows with more or fewer fields than the header: padded with missing values, or refused"),
  opt("id_column", "string", undefined, 'The identifier column: its role becomes `"id"` (it is never deleted)'),
  opt("numeric_policy", "object", undefined, "Numbers a double cannot hold exactly: accept them", {
    children: [
      field("underflow", "boolean", "Accept numbers too small to hold (they become 0)"),
      field("excess", "boolean", "Accept numbers with more digits than a double holds (they are rounded)"),
      field("invalid", "boolean", "Accept values that look numeric but are not (they become missing)"),
      field("columns", "Record<string, { underflow?, excess?, invalid? }>", "The same choices, per column"),
    ],
  }),
  opt("roles", "Record<string, Role>", undefined, "Column roles by name", { detail: `\`{ column_name: role }\`, each role ${ROLES}. Omitted: identifier-like columns are \`"id"\`, the others \`"feature"\`.` }),
  opt("target", "string", undefined, 'The target column (its role becomes `"target"`)'),
];

export const COLUMN: ApiItem[] = [
  field("name", "string", "The column's name"),
  field("type", "StoredColumnType", '`"Integer"`, `"Float"`, `"Boolean"`, `"Categorical"`, `"Text"`, `"Date"` or `"Datetime"`'),
  field("role", "Role", `Its role: ${ROLES}`),
  field("missing", "number", "Its number of missing cells"),
];

export const CSV_OPTIONS: ApiItem[] = [
  opt("separator", '"," | ";" | "\\t" | "|"', '","', "The field separator"),
  opt("decimal", '"." | ","', '"."', "The decimal mark"),
  opt("na_token", "string", '""', "What a missing value is written as"),
  opt("include_row_ids", "boolean", "false", "Add the row ids as the first column"),
  opt("bom", "boolean", "false", "Start the file with a byte-order mark (for Excel)"),
  opt("line_ending", '"\\n" | "\\r\\n"', '"\\n"', "The line ending"),
];

export const ROW_SELECTION: ApiItem = opt("row_selection", "RowSelection", "null", "The rows: all of them, a list, or a slice", {
  detail: "`null` (or omitted): every row. An array of 0-based row indexes, negative ones counting from the end (`[0, 5, -1]`). Or a slice `{ start, stop, step }`, as in Python (`{ start: 0, stop: 50, step: 2 }`; each part optional).",
});

export const ZIP_NOTE = "The file can also be a ZIP the No-Code website downloaded (several files as one ZIP, or an element's ZIP): the one file of this kind inside it is read.";

export const COLUMN_SELECTOR = "An array of column names or 0-based indexes, or a column selector `{ mode, explicit, rules, combine }` (see any preprocessing function's **columns**).";

export const PROFILE: ApiItem[] = [
  field("summary", "ProfileSummaryRow[]", "One row per column: count, missing, mean, standard deviation, quartiles, skewness, kurtosis, mode, unique count…", {
    children: [
      field("column", "string", "The column's name"),
      field("kind", '"numeric" | "categorical"', "How it is summarised"),
      field("count", "number", "Values present"),
      field("missing", "number", "Missing values"),
      field("mean", "number | null", "The mean (numeric columns)"),
      field("std_sample", "number | null", "The sample standard deviation"),
      field("min", "number | null", "The minimum"),
      field("q1", "number | null", "The first quartile"),
      field("median", "number | null", "The median"),
      field("q3", "number | null", "The third quartile"),
      field("max", "number | null", "The maximum"),
      field("skewness", "number | null", "The skewness"),
      field("kurtosis", "number | null", "The excess kurtosis"),
      field("most_frequent", "string | null", "Categorical columns: the first 8 levels as `category:count(pp.p%)`, joined by `; `"),
      field("unique_count", "number", "Distinct values"),
      field("mode", "number | string | null", "The most frequent value"),
      field("mode_count", "number", "How often the mode occurs"),
      field("cv", "number | null", "The coefficient of variation"),
      field("zero_count", "number | null", "Zeros"),
      field("zero_fraction", "number | null", "The share of zeros"),
    ],
  }),
  field("frequencies", "Array<{ column, count, missing, levels }>", "Categorical and text columns: every level with its count and proportion, most frequent first"),
  field("target_frequencies", "Record<string, unknown> | null", "The target's class balance (Categorical, Boolean or Integer target), else null"),
  field("correlations", "CorrelationResult", "The Pearson correlations of the numeric columns (see **correlations**)"),
  field("missing_values", "number", "Missing cells over every column"),
  field("missing_by_column", "Record<string, number>", "Missing cells per column"),
  field("co_missingness", "Record<string, unknown>", "Which columns are missing together"),
  field("version", "number", "The version described"),
  field("fingerprint", "string", "That version's fingerprint"),
];

export const CORRELATION_RESULT: ApiItem[] = [
  field("method", '"pearson" | "spearman" | "kendall"', "The method"),
  field("columns", "string[]", "The numeric columns, in the matrix's order"),
  field("matrix", "Array<Array<number | null>>", "The correlation of each pair (null when it is undefined)"),
  field("p_values", "Array<Array<number | null>>", "The p-value of each correlation"),
  field("pairwise_counts", "number[][]", "The rows used for each pair (both values present)"),
  field("undefined_reasons", "Array<Array<string | null>>", "Why a correlation is undefined (a constant column…)"),
];

export const PRINT_OPTIONS: ApiItem[] = [
  opt("nb_rows_to_print", "number", "20", "The number of rows printed"),
  opt("start_with_row", "number", "0", "The first row (0-based; negative counts from the end)"),
  opt("step", "number", "1", "Print every `step`-th row"),
  opt("cols_to_include", "Array<string | number> | null", "null", "Only these columns (names or 0-based indexes); null: every column"),
  opt("cols_to_exclude", "Array<string | number> | null", "null", "Every column but these; null: none"),
  opt("max_col_width", "number", "24", 'Longer values are cut and end with "…"'),
  opt("width", "number", "the terminal's width, else 120", "The line width: wider tables wrap into groups of columns"),
  opt("show_types", "boolean", "true", "A row with each column's type under the header"),
  opt("na", "string", '"·"', "What a missing value is printed as"),
  opt("output", "{ write(text: string): unknown }", "process.stdout", "Where the text goes (printDataset only)"),
];

export const PROFILE_PRINT_OPTIONS: ApiItem[] = [
  opt("sections", 'Array<"summary" | "frequencies" | "missing">', '["summary", "frequencies", "missing"]', "The parts of the profile printed"),
  opt("width", "number", "the terminal's width, else 120", "The line width"),
  opt("output", "{ write(text: string): unknown }", "process.stdout", "Where the text goes (printProfile only)"),
];

export const SPLIT_DATASETS: ApiItem[] = [
  field("train", "Dataset", "The training part"),
  field("validation", "Dataset | undefined", "The validation part (train – validation and train – validation – test)"),
  field("test", "Dataset | undefined", "The test part (train – test and train – validation – test)"),
  field("step_outputs", "StepOutput[] | undefined", "The datasets of the steps marked **download_after**", {
    children: [field("step_index", "number", "The step's index in the script"), field("op_id", "string", "The step's operation id"), field("dataset", "Dataset | SplitDatasets", "Its dataset (split like the final one, unless `output.intermediate` is `\"full\"`)")],
  }),
];

export const FIX_OPTIONS: ApiItem[] = [
  opt("ragged", '"pad" | "drop" | "join" | false', 'the proposal ("join" when long rows exist, else "pad")', "Rows with more or fewer fields than the header", { detail: '`"pad"` adds missing values, `"drop"` drops the rows, `"join"` joins the extra fields into the last column, `false` leaves them as they are.' }),
  opt("rename_headers", "boolean", "true", "Empty or duplicate column names are renamed"),
  opt("drop_empty", "boolean", "false", "Drop fully empty rows and columns", {
    detail:
      "Missing values can be handled through the normal DataScript preprocessing workflow, which provides proper missing-value handling methods. Users should enable dropping empty rows/columns only when they are certain they do not want to use a mathematical imputation or other preprocessing method for those values.",
  }),
  opt("unify_missing", "boolean | string[]", "true", 'Cells spelled as missing ("NA", "null", "?"…) become empty', { detail: "`true`: the spellings found; `false`: none; or the array of spellings." }),
  opt("unify_dates", "boolean | Record<string, DateFormatId>", "true", "Columns of dates written in several formats become ISO dates", { detail: "`true`: each column's most frequent format; `false`: none; or `{ column_name: format_id }`. A cell that reads as several dates (03/04/2024) and has no decision is kept as written, with a note, and is therefore missing in the fixed dataset: give its date in **date_decisions**." }),
  opt("date_decisions", "Record<string, Record<string, string>>", undefined, "Decisions for ambiguous dates", { detail: '`{ column_name: { row: "YYYY-MM-DD" } }`, rows as 0-based data rows, for example `{ signup_date: { "4": "2024-04-03" } }`.' }),
  opt("unify_booleans", "boolean | Record<string, { true_tokens: string[]; false_tokens: string[] }>", "true", "Columns of true / false written in several ways become booleans"),
  opt("numbers", 'boolean | Record<string, { decimal: "." | ","; thousands: string | null }>', "true", "Columns of numbers written with separators, currency, percent or spaces become plain numbers"),
  opt("redecode", "ImportEncoding | false", "false", "Decode the file's bytes again with this encoding first", { detail: "No-Code never does it on its own." }),
  opt("steps", "FixStep[] | string", undefined, "Replay these steps (or the steps of a `spinoml-fix-script` file, by path) exactly", { detail: "The problems found are then not used. The file can also be the ZIP Fix Dataset saves." }),
  opt("into", '"same" | "new"', '"same"', "With a Dataset input: a new version of the same handle, or a new handle (the input is kept as it was)"),
];

export const FIX_REPORT: ApiItem[] = [
  field("ok", "true", "The fix succeeded (a failure throws `FixFailedError`)"),
  field("problems_found", "Array<{ id: string; text: string }>", "What was found, as No-Code shows it"),
  field("steps_applied", "FixStep[]", "The steps that ran (Fix script steps)"),
  field("notes", "Array<{ step, column, row, value, message }>", "Cells a step could not handle (rows as 0-based data rows)"),
  field("output_file", "string | null", "The written path, or null"),
  field("dataset", "Dataset", "The fixed dataset"),
  field("fix_script", "FixScriptFile", "A Fix script No-Code can open (Data › Fix Dataset)"),
  { name: "saveFixScript", kind: "method", signature: "saveFixScript(file: string): Promise<string>", summary: "Write **fix_script** as JSON; returns the path written" },
];

export const TRAIN_OPTIONS: ApiItem[] = [
  opt("task", '"auto" | "regression" | "classification"', '"auto"', "The task", { detail: '`"auto"`: from the target\'s type. An Integer target needs a choice, as in No-Code.' }),
  opt("features", "{ include: Array<string | number> } | { exclude: Array<string | number> }", 'every column except the target and the columns whose role is not "feature"', "The feature columns", { detail: 'Either `{ include: [...] }` or `{ exclude: [...] }`, with column names or 0-based indexes.' }),
  opt("validation_data", "string | Dataset", undefined, 'A separate validation dataset (a path or a Dataset): No-Code\'s "Use a validation dataset"'),
  opt("protocol", "ProtocolOptions", "a stratified, shuffled hold-out of 20 %", "How the model is evaluated", {
    children: [
      field("kind", "ProtocolKind", 'The protocol: `"holdout"`, `"train_val_test"`, `"kfold"`, `"repeated_kfold"`, `"stratified_kfold"`, `"group_kfold"`, `"leave_one_out"`, `"leave_p_groups_out"`, `"temporal"`, `"time_series_cv"` or `"none"`'),
      field("test", "number", "The share held out (hold-out), for example 0.2"),
      field("validation", "number", "The validation share (train – validation – test)"),
      field("n_folds", "number", "Folds of a cross-validation"),
      field("n_repeats", "number", "Repeats of a repeated cross-validation"),
      field("stratify", "boolean", "Stratify by the target"),
      field("shuffle", "boolean", "Shuffle the rows first"),
      field("group_column", "string", 'Group cross-validation: the column (default: the one whose role is "group")'),
      field("time_column", "string", 'Time-series split: the column (default: the one whose role is "time")'),
      field("p", "number", "Leave-p-groups-out: p"),
      field("refit", "boolean", "Refit the final model on every row after the evaluation"),
    ],
  }),
  opt("seed", "string | number | bigint", '"0"', "The seed of every random choice", { detail: "Digits only; anything else is refused (never replaced by 0)." }),
  opt("baselines", "boolean", "true", "Score the baseline models on the same splits"),
  opt("permutation_importance", "{ n_repeats?: number; scoring?: string; seed?: string | number | bigint } | null", "null", "Compute permutation importance"),
  opt("script", "DataScript | string | object", undefined, "A preprocessing script refitted inside every training part", { detail: "A `DataScript`, the path of a script file, or its object. The data must be as imported (not preprocessed already)." }),
  opt("config", "string | object", undefined, "A training configuration (`spinoml-training-config`, a path or its object), applied first", { detail: "Explicit options win over it. The file can also be a ZIP the website downloaded." }),
  opt("on_progress", "(p: TrainingProgress) => void", undefined, "Called with the progress", { detail: "`{ stage, done, total, label? }`. The same as `run.on(\"progress\", …)`." }),
];

export const LIFECYCLE_OPTIONS: ApiItem[] = [
  opt("checkpoint", "CheckpointOptions", undefined, "Checkpoint files (the MLP trained in epochs)", {
    children: [
      field("every_epochs", "number", "Write a checkpoint every this many epochs (0: none; a pause still writes one when **directory** is set)"),
      field("directory", "string", "The folder of the checkpoint files (made when missing)"),
      field("file_name", "string", "One file name for every checkpoint (each replaces the last); default `<label>_fit<k>_epoch<e>_checkpoint.json`"),
    ],
  }),
  opt("resume_from", "string | object", undefined, "A checkpoint file (or its object) to continue from", { detail: "The same training only: another one throws `CheckpointMismatchError`. The file can also be a ZIP the website downloaded." }),
];

export const PREDICT_OPTIONS: ApiItem[] = [
  opt("threshold", "number", "the model's", "Binary classification: the probability of the positive class above which it is predicted"),
  opt("seed", "string | number | bigint", '"0"', "Recorded in `metadata` (no prediction step draws random numbers)"),
  opt("data_state", '"raw" | "preprocessed"', undefined, "When SpinoML cannot tell whether the rows are as imported or already preprocessed (No-Code asks): say it"),
];

export const MODEL_OUTPUT: ApiItem[] = [
  field("predictions", "Array<number | string | boolean>", "One prediction per selected row (class labels for a classifier)"),
  field("proba", "number[][] | null", "Rows × classes, in **class_labels** order (Gaussian mixture: rows × components)"),
  field("class_labels", "string[] | null", "The classes"),
  field("scores", "number[] | null", "Anomaly scores (isolation forest), distances to the centres (k-means)"),
  field("components", "number[][] | null", "PCA: each row's coordinates on the components"),
  field("threshold_applied", "number | null", "The threshold used (binary classification)"),
  field("positive_class", "string | null", "The positive class (binary classification)"),
  field("extrapolation", "object | null", "Rows outside the training data's range", { children: [field("out_of_range", "string[][]", "Per row, the features out of range"), field("mahalanobis_percentile", "number[]", "Per row, its Mahalanobis distance percentile"), field("flagged", "boolean[]", "Per row, flagged as extrapolation"), field("summary", "object", "`{ rows_out_of_range, rows_beyond_p99, per_feature }`")] }),
  field("metrics", "object", "The metrics, when the rows have the true values", {
    children: [field("status", '"computed" | "no_ground_truth" | "not_applicable" | "unavailable"', "Whether metrics were computed"), field("reason", "string | null", "Why not"), field("n", "number | null", "Rows scored"), field("values", "Record<string, MetricView> | null", "Each metric: `{ label, value, direction, ci, note }`")],
  }),
  field("row_indexes", "number[]", "The source row index of each prediction"),
  field("dropped_rows", "number[]", "Selected rows the model's preprocessing dropped (no prediction)"),
  field("model_identity", "ModelIdentity", "`{ file_name, model_type, model_fingerprint }`"),
  field("metadata", "object", "Where the prediction comes from: dataset fingerprint and file, time, SDK and engine versions, seed, threshold, row selection, preprocessing replayed"),
  field("warnings", "string[]", "Messages to read"),
  field("embedded_preprocessing", "boolean", "The model carried preprocessing, replayed on the rows"),
  { name: "saveCsv", kind: "method", signature: "saveCsv(file: string): Promise<string>", summary: "Write No-Code's predictions CSV of these rows (Predict › Download)" },
  { name: "saveOutputs", kind: "method", signature: "saveOutputs(file: string): Promise<string>", summary: "Write No-Code's model outputs file of these rows (Visualize Data reads it)" },
];

export const EXPORT_SETTINGS: ApiItem[] = [
  opt("width_mm", "number", "the Visualize Data default", "Width in millimetres"),
  opt("height_mm", "number", "the Visualize Data default", "Height in millimetres"),
  opt("font_size", "number", "the Visualize Data default", "Font size in points"),
  opt("scale", "number", "4", "PNG / PDF pixels per CSS pixel"),
  opt("dpi", "number", undefined, "Instead of **scale**: dots per inch (scale = dpi / 96)"),
];

export const LINK = {
  dataScript: nodeDocHref("data/DataScript"),
  dataset: nodeDocHref("data/Dataset"),
  model: nodeDocHref("models/Model"),
  trainingRun: nodeDocHref("models/TrainingRun"),
  trainingResult: nodeDocHref("models/TrainingResult"),
  trainedModel: nodeDocHref("models/TrainedModel"),
  chart: nodeDocHref("charts/Chart"),
  errors: nodeDocHref("spinoml/errors"),
};
