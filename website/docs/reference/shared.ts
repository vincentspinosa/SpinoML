/**
 * Items shared by several pages of the Documentation: option objects and results that more than
 * one function takes or returns. `types.ts` gives each named type its own page from them.
 */
import { docHref } from "../../pages/docs/reference";
import { field, method, opt, req, values, type ApiItem } from "./model";

const M = (name: string, signature: string, summary: string): ApiItem => method(name, signature, summary);

// ── Values used in several places ─────────────────────────────────────────

export const ROLE_VALUES = values({
  '"feature"': "The models learn from it",
  '"target"': "The column to predict. One column at most",
  '"id"': "An identifier: kept beside the data, never given to a model",
  '"group"': "Rows with the same value belong together (one patient, one customer): `\"group_kfold\"` keeps them in the same part. One column at most",
  '"time"': "The order of the rows in time, for `\"temporal\"` and `\"time_series_cv\"`. One column at most",
  '"weight"': "How much each row counts in the training: a number, 0 or more, never missing (0: the row is not used). The models don't learn from it. One column at most",
  '"stratify"': "Every part of a split gets the same share of each of its values. One column at most",
  '"exclude"': "Left out of the training",
});

export const COLUMN_TYPE_VALUES = values({
  '"Integer"': "Whole numbers",
  '"Float"': "Decimal numbers",
  '"Boolean"': "true or false",
  '"Categorical"': "Categories: a text that repeats, such as a city",
  '"Text"': "Free text, such as a comment",
  '"Date"': "A day: `2024-12-31`",
  '"Datetime"': "A day and a time, to the millisecond: `2024-12-31T18:30:00`",
});

export const ENCODING_VALUES = values({
  '"utf-8"': "The usual encoding",
  '"utf-8-bom"': "UTF-8 with a byte-order mark, as Excel writes it",
  '"utf-16le"': "UTF-16, little-endian",
  '"utf-16be"': "UTF-16, big-endian",
  '"iso-8859-1"': "Latin-1: Western Europe, older files",
  '"windows-1252"': "Western Europe, older Windows files",
});

export const DATE_FORMAT_VALUES = values({
  '"YYYY-MM-DD"': "`2024-12-31`",
  '"YYYY/MM/DD"': "`2024/12/31`",
  '"DD/MM/YYYY"': "`31/12/2024`",
  '"MM/DD/YYYY"': "`12/31/2024`",
  '"DD-MM-YYYY"': "`31-12-2024`",
  '"MM-DD-YYYY"': "`12-31-2024`",
});

export const TASK_VALUES = values({
  '"regression"': "The target is a quantity",
  '"binary"': "The target has two classes",
  '"multiclass"': "The target has three classes or more",
  '"clustering"': "No target: the model makes groups of rows",
  '"anomaly"': "No target: the model finds unusual rows",
});

export const FAMILY_VALUES = values({
  '"regression"': "Predicts a quantity",
  '"classification"': "Predicts a class",
  '"clustering"': "Makes groups of rows, without a target",
  '"anomaly"': "Finds unusual rows, without a target",
});

export const DIRECTION_VALUES = values({ '"higher"': "A larger value is better", '"lower"': "A smaller value is better", '"none"': "Neither: the metric only describes" });

const WORDS: ApiItem[] = [
  req("trueTokens", "string[]", 'The words that mean true, for example `["yes"]`'),
  req("falseTokens", "string[]", 'The words that mean false, for example `["no"]`'),
];
export const BOOLEAN_WORDS = WORDS;

// ── Reading a file ────────────────────────────────────────────────────────

export const NUMERIC_AFFIX: ApiItem[] = [
  req("prefix", "string", 'The text before the number: `"$"`, or `""` for none'),
  req("suffix", "string", 'The text after the number: `" kg"`, or `""` for none'),
];

export const COLUMN_TYPE_OPTION: ApiItem[] = [
  req("name", "string", "The column's name"),
  req("type", "StoredColumnType", "Its type", COLUMN_TYPE_VALUES),
  opt("convertFailuresToMissing", "boolean", "false", "What to do with a value that can't be converted", values({ true: "It becomes missing", false: "The file is not read, and the message lists the rows" })),
];

/** `Dataset.load` options. */
export const LOAD_OPTIONS: ApiItem[] = [
  opt("encoding", '"auto" | ImportEncoding', '"auto"', "The character encoding of the file", values({ '"auto"': "It is detected", ...Object.fromEntries(ENCODING_VALUES.values.map((v) => [v.value, v.doc])) })),
  opt("separator", "string", '"auto"', "What separates the fields", {
    detail: 'Any text that is not empty. `"auto"` detects a comma, a semicolon, a tab or a pipe. Give the separator to force it: `"\\t"` for a TSV file.',
  }),
  opt("quoteChar", "string", '"\\""', "The character around a field that holds a separator", { detail: "Exactly one character." }),
  opt("escapeChar", "string", '"\\""', "The character before a quote inside a quoted field", { detail: "Exactly one character." }),
  opt("header", '"auto" | "present" | "absent" | boolean', '"auto"', "Whether the first row holds the names of the columns", values({
    '"auto"': "It is detected",
    '"present"': "The first row holds the names",
    '"absent"': "The first row is data: the columns are named `column_1`, `column_2`…",
    true: 'The same as `"present"`',
    false: 'The same as `"absent"`',
  })),
  opt("skipRows", "number", "0", "Rows to skip at the top of the file, before the header", { detail: "A whole number ≥ 0." }),
  opt("skipFooterRows", "number", "0", "Rows to skip at the end of the file", { detail: "A whole number ≥ 0." }),
  opt("commentPrefix", "string | null", "null", "Lines that start with this text are ignored", { detail: 'For example `"#"`. `null` or `""`: no line is a comment.' }),
  opt("trim", "boolean", "true", "Remove the spaces around every field", values({ true: "Removed", false: "Kept: `Paris` and ` Paris` are two values" })),
  opt("decimal", '"auto" | "." | ","', '"auto"', "The decimal mark of the numbers", values({ '"auto"': "It is detected", '"."': "`3.14`", '","': "`3,14`" })),
  opt("thousands", '"auto" | ThousandsSeparator', '"auto"', "The thousands separator of the numbers", values({ '"auto"': "It is detected", '","': "`1,234`", '"."': "`1.234`", '" "': "`1 234`", '"\'"': "`1'234`", null: "None" })),
  opt("missingTokens", "string[]", '["", "NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "#N/A", "-", "?"]', "The words read as a missing value, in every column", {
    detail: 'Your list replaces the default one: `["", "NA", "unknown"]`. An empty cell is always missing.',
  }),
  opt("columnMissingTokens", "Record<string, string[]>", undefined, "The words read as a missing value, for some columns", { detail: '`{ column_name: [words] }`, for example `{ age: ["-1"] }`.' }),
  opt("booleanTokens", '"auto" | BooleanTokens', '"auto"', "The words read as true and false", { ...values({ '"auto"': "They are detected: yes and no, true and false…" }), children: WORDS }),
  opt("columnBooleanTokens", "Record<string, BooleanTokens>", undefined, "The words read as true and false, for some columns", { detail: "`{ column_name: { trueTokens, falseTokens } }`.", children: WORDS }),
  opt("numericAffixes", '"auto" | "off" | Record<string, NumericAffix>', '"auto"', "Currency signs, percent signs and units around the numbers", {
    ...values({ '"auto"': "They are detected and removed: `$12` is read 12", '"off"': "They are not removed: the column stays a text" }),
    detail: 'Or by column: `{ price: { prefix: "$", suffix: "" } }`.',
    children: NUMERIC_AFFIX,
  }),
  opt("dateFormat", "DateFormatId", '"YYYY-MM-DD"', "How the dates are written, in every column of dates", DATE_FORMAT_VALUES),
  opt("columnDateFormats", "Record<string, DateFormatId>", undefined, "How the dates are written, for some columns", { detail: '`{ column_name: format }`, for example `{ signup_date: "DD/MM/YYYY" }`.', ...DATE_FORMAT_VALUES }),
  opt("columns", "ColumnTypeOption[]", undefined, "The type of some columns, instead of the detected one", { detail: 'One object for each column: `[{ name: "zip_code", type: "Categorical" }]`.', children: COLUMN_TYPE_OPTION }),
  opt("raggedPolicy", '"pad_missing" | "reject"', '"pad_missing"', "What to do with rows that have fewer fields than the header", values({ '"pad_missing"': "The fields that lack become missing values", '"reject"': "The file is not read: **needsFixing** says why" })),
  opt("idColumn", "string", undefined, 'The column that identifies the rows: it gets the role `"id"`', { detail: "It stays in the data, and no model learns from it." }),
  opt("numericPolicy", "object", undefined, "What to do with numbers that can't be stored exactly", {
    children: [
      opt("underflow", "boolean", "false", "Numbers too close to 0, such as `1e-400`", values({ true: "They become 0", false: "The file is not read" })),
      opt("excess", "boolean", "true", "Numbers with more digits than can be stored (about 16)", values({ true: "They are rounded, and a warning says so", false: "The file is not read" })),
      opt("columns", "Record<string, { underflow?: boolean; excess?: boolean }>", undefined, "The same two choices, for some columns: `{ weight: { excess: false } }`", { children: [opt("underflow", "boolean", "false", "Numbers too close to 0", values({ true: "They become 0", false: "The file is not read" })), opt("excess", "boolean", "true", "Numbers with too many digits", values({ true: "They are rounded", false: "The file is not read" }))] }),
    ],
  }),
  opt("roles", "Record<string, Role>", undefined, "The role of some columns, by name", {
    detail: "`{ column_name: role }`. Without it, a column that looks like an identifier gets `\"id\"` (from 20 rows), and the others `\"feature\"`.",
    ...ROLE_VALUES,
  }),
  opt("target", "string", undefined, 'The column to predict: it gets the role `"target"`'),
];

export const COLUMN: ApiItem[] = [
  field("name", "string", "The column's name"),
  field("type", "StoredColumnType", "Its type", COLUMN_TYPE_VALUES),
  field("role", "Role", "How a training uses it", ROLE_VALUES),
  field("missing", "number", "Its number of missing cells"),
];

export const CSV_OPTIONS: ApiItem[] = [
  opt("separator", '"," | ";" | "\\t" | "|"', '","', "What separates the fields", values({ '","': "Comma", '";"': "Semicolon: for Excel in many European countries", '"\\t"': "Tab: a TSV file", '"|"': "Pipe" })),
  opt("decimal", '"." | ","', '"."', "The decimal mark", values({ '"."': "`3.14`", '","': "`3,14`: choose another separator than the comma" })),
  opt("naToken", "string", '""', "What is written for a missing value"),
  opt("includeRowIds", "boolean", "false", "Add the identifiers that SpinoML gives to the rows, as the first column"),
  opt("bom", "boolean", "false", "Start the file with a byte-order mark: Excel then reads the accents well"),
  opt("lineEnding", '"\\n" | "\\r\\n"', '"\\n"', "What ends each line", values({ '"\\n"': "Linux and macOS", '"\\r\\n"': "Windows" })),
];

export const ROW_SELECTION_FIELDS: ApiItem[] = [
  opt("start", "number | null", "0", "The first row. A negative number counts from the end"),
  opt("stop", "number | null", "the number of rows", "The row after the last one. A negative number counts from the end"),
  opt("step", "number | null", "1", "One row in **step**. A negative number goes backwards, and 0 is refused"),
];
export const ROW_SELECTION: ApiItem = opt("rowSelection", "RowSelection", "null", "Which rows: all of them, a list, or a range", {
  detail: "- `null`: every row.\n- A list of row numbers, from 0. A negative one counts from the end: `[0, 5, -1]`.\n- A range, as a slice in Python: `{ start: 0, stop: 50, step: 2 }`.\n\nA selection with no row, or with a row that doesn't exist, throws `RowSelectionError`.",
  children: ROW_SELECTION_FIELDS,
});

export const ZIP_NOTE = "The file can also be a ZIP that holds one file of this kind.";

// ── Choosing columns ──────────────────────────────────────────────────────

const OP_VALUES = values({ '"<"': "Less than **value**", '"<="': "Less than or equal to **value**", '">"': "More than **value**", '">="': "More than or equal to **value**", '"=="': "Exactly **value**" });
export const COLUMN_RULE: ApiItem[] = [
  req("by", '"type" | "role" | "name" | "missingPct" | "cardinality"', "What the rule looks at", values({
    '"type"': "The type of the column. Give **types**",
    '"role"': "The role of the column. Give **roles**",
    '"name"': "The name of the column. Give **match** and **value**",
    '"missingPct"': "The percentage of missing values, 0 to 100. Give **op** and **value**",
    '"cardinality"': "The number of different values. Give **op** and **value**",
  })),
  opt("types", "TypeGroup[]", undefined, 'The types to choose, when **by** is `"type"`', values({
    '"numeric"': "Integer, Float and Boolean",
    '"categorical"': "Categorical",
    '"text"': "Text",
    '"temporal"': "Date and Datetime",
    ...Object.fromEntries(COLUMN_TYPE_VALUES.values.map((v) => [v.value, v.doc])),
  })),
  opt("roles", "Role[]", undefined, 'The roles to choose, when **by** is `"role"`', ROLE_VALUES),
  opt("match", '"equals" | "prefix" | "suffix" | "contains" | "regex"', undefined, 'How the name is compared with **value**, when **by** is `"name"`', values({
    '"equals"': "The name is **value**",
    '"prefix"': "The name starts with **value**",
    '"suffix"': "The name ends with **value**",
    '"contains"': "**value** is somewhere in the name",
    '"regex"': "The regular expression in **value** finds something in the name",
  })),
  opt("op", '"<" | "<=" | ">" | ">=" | "=="', undefined, 'How the number is compared, when **by** is `"missingPct"` or `"cardinality"`', OP_VALUES),
  opt("value", "string | number", undefined, 'The text to compare with, when **by** is `"name"`; the number, for `"missingPct"` and `"cardinality"`'),
  opt("caseSensitive", "boolean", "false", 'When **by** is `"name"`: whether `Age` and `age` are different', values({ true: "They are different", false: "They are the same" })),
];
export const COLUMN_SELECTOR_FIELDS: ApiItem[] = [
  opt("mode", '"include" | "exclude"', '"include"', "What the choice below means", values({ '"include"': "The step applies to these columns", '"exclude"': "The step applies to every column but these" })),
  opt("explicit", "Array<string | number>", "[]", "Columns given one by one: names, or numbers from 0"),
  opt("rules", "ColumnRule[]", "[]", 'Columns chosen by what they are: `{ by: "type", types: ["numeric"] }`', { children: COLUMN_RULE }),
  opt("combine", '"any" | "all"', '"any"', "With several rules, how many a column must meet", values({ '"any"': "At least one", '"all"': "All of them" })),
];
export const COLUMN_SELECTOR_DETAIL = 'Give a list of names, or of numbers from 0: `["age", "income"]`, `[0, 3]`. Or choose columns by what they are: `{ rules: [{ by: "type", types: ["numeric"] }] }` takes every numeric column. Rules take the features only: name a column that has another role (`"target"`, `"id"`, `"weight"`…).';

// ── Profile ───────────────────────────────────────────────────────────────

export const PROFILE_SUMMARY_ROW: ApiItem[] = [
  field("column", "string", "The column's name"),
  field("kind", '"numeric" | "categorical"', "Which statistics apply to it", values({ '"numeric"': "The mean, the quartiles… are given", '"categorical"': "Only the counts, the mode and **mostFrequent** are given" })),
  field("count", "number", "Its values that are not missing"),
  field("missing", "number", "Its missing values"),
  field("mean", "number | null", "The mean"),
  field("stdSample", "number | null", "The sample standard deviation (divided by n − 1)"),
  field("min", "number | null", "The smallest value"),
  field("q1", "number | null", "The first quartile: 25 % of the values are below it"),
  field("median", "number | null", "The median: half of the values are below it"),
  field("q3", "number | null", "The third quartile: 75 % of the values are below it"),
  field("max", "number | null", "The largest value"),
  field("skewness", "number | null", "The skewness: 0 when the values spread the same way on both sides, above 0 with a long tail to the right"),
  field("kurtosis", "number | null", "The excess kurtosis: 0 for a bell curve, above 0 with more extreme values"),
  field("mostFrequent", "string | null", "Categories: the 8 most frequent, as `category:count(pp.p%)`, separated by `; `"),
  field("uniqueCount", "number", "Its number of different values"),
  field("mode", "number | string | null", "The most frequent value"),
  field("modeCount", "number", "How many times the mode occurs"),
  field("cv", "number | null", "The coefficient of variation: the standard deviation divided by the mean"),
  field("zeroCount", "number | null", "Its number of zeros"),
  field("zeroFraction", "number | null", "Its share of zeros, 0 to 1"),
];

export const CORRELATION_RESULT: ApiItem[] = [
  field("method", '"pearson" | "spearman" | "kendall"', "The coefficient", values({ '"pearson"': "How close the points are to a straight line", '"spearman"': "How well one column goes up (or down) with the other, on the ranks", '"kendall"': "The same idea, by counting the pairs of rows in the same order" })),
  field("columns", "string[]", "The numeric columns, in the order of the matrix"),
  field("matrix", "Array<Array<number | null>>", "The correlation of each pair, −1 to 1; null when it can't be computed"),
  field("pValues", "Array<Array<number | null>>", "The p-value of each correlation"),
  field("pairwiseCounts", "number[][]", "The number of rows used for each pair (both values are present)"),
  field("undefinedReasons", "Array<Array<string | null>>", "Why a correlation can't be computed, for example a constant column"),
];

export const PROFILE: ApiItem[] = [
  field("formatVersion", "string", "The version of this description"),
  field("summary", "ProfileSummaryRow[]", "The statistics of each column: counts, mean, quartiles, mode…", { children: PROFILE_SUMMARY_ROW }),
  field("frequencies", "object[]", "The categories of each category or text column, the most frequent first", {
    children: [
      field("column", "string", "The column's name"),
      field("count", "number", "Its values that are not missing"),
      field("missing", "number", "Its missing values"),
      field("levels", "object[]", "Its categories", { children: [field("category", "string", "The category"), field("count", "number", "Its number of rows"), field("proportion", "number", "Its share of the rows, 0 to 1")] }),
    ],
  }),
  field("targetFrequencies", "object | null", "The balance of the classes of the target; null without a target that holds classes", {
    children: [
      field("columnName", "string", "The target"),
      field("classes", "Array<{ label: string; count: number }>", "Each class, and its number of rows"),
      field("missingCount", "number", "Rows where the target is missing"),
      field("entropy, normalizedEntropy", "number", "How balanced the classes are. Normalized: 1 when they all have the same size"),
      field("imbalanceRatio", "number", "The size of the largest class divided by that of the smallest"),
      field("majorityShare", "number", "The share of the largest class, 0 to 1"),
      field("warnings", "string[]", "What to know, for example a class with very few rows"),
    ],
  }),
  field("correlations", "CorrelationResult", "The Pearson correlations of the numeric columns", { children: CORRELATION_RESULT }),
  field("missingValues", "number", "The missing cells of the whole table"),
  field("missingByColumn", "Record<string, number>", "The missing cells of each column"),
  field("coMissingness", "object", "Which columns are missing in the same rows", {
    children: [
      field("columns", "string[]", "The columns with missing values"),
      field("missingCount", "number[]", "Their missing cells"),
      field("bothMissing", "number[][]", "For each pair, the rows where both are missing"),
      field("indicatorCorrelation", "Array<Array<number | null>>", "For each pair, the correlation between “is missing” in one and in the other"),
    ],
  }),
  field("version", "number", "The version of the dataset that is described"),
  field("fingerprint", "string", "The fingerprint of that version"),
];

const OUTPUT_STREAM = "object";
const WRITE = { children: [method("write", "write(text: string): unknown", "Receives the text")] };
export const PRINT_OPTIONS: ApiItem[] = [
  opt("rows", "number", "20", "The number of rows to print"),
  opt("start", "number", "0", "The first row, from 0. A negative number counts from the end"),
  opt("step", "number", "1", "Print one row in **step**"),
  opt("include", "Array<string | number> | null", "null", "Print only these columns: names, or numbers from 0. `null`: every column"),
  opt("exclude", "Array<string | number> | null", "null", "Print every column but these. `null`: none is left out"),
  opt("maxColWidth", "number", "24", "The widest a column can be: a longer value is cut and ends with `…`"),
  opt("width", "number", "the terminal's width, else 120", "The width of a line: a wider table is printed in several groups of columns"),
  opt("showTypes", "boolean", "true", "Print the type of each column under its name"),
  opt("na", "string", '"·"', "What is printed for a missing value"),
  opt("output", OUTPUT_STREAM, "process.stdout", "Where the text goes: any object with a `write` method, such as a file stream. Only for `printDataset`", WRITE),
];

export const PROFILE_PRINT_OPTIONS: ApiItem[] = [
  opt("sections", 'Array<"summary" | "frequencies" | "missing">', '["summary", "frequencies", "missing"]', "The parts of the profile to print", values({ '"summary"': "The statistics of each column", '"frequencies"': "The categories and their counts", '"missing"': "The missing values" })),
  opt("width", "number", "the terminal's width, else 120", "The width of a line"),
  opt("output", OUTPUT_STREAM, "process.stdout", "Where the text goes: any object with a `write` method, such as a file stream. Only for `printProfile`", WRITE),
];

// ── Scripts ───────────────────────────────────────────────────────────────

export const STEP_OUTPUT: ApiItem[] = [
  field("stepIndex", "number", "The position of the step in the script, from 0"),
  field("opId", "string", "The operation of the step, for example `scale_standard`"),
  field("dataset", "Dataset | SplitDatasets", "The dataset after this step: its parts when the script splits, unless **intermediate** is `\"full\"`"),
];
export const SPLIT_DATASETS: ApiItem[] = [
  field("train", "Dataset", "The training part"),
  field("validation", "Dataset | undefined", "The validation part, when there is one"),
  field("test", "Dataset | undefined", "The test part, when there is one"),
  field("stepOutputs", "StepOutput[] | undefined", "The datasets after the steps marked **keepOutput**", { children: STEP_OUTPUT }),
];

// ── fixData ───────────────────────────────────────────────────────────────

export const FIXABLE_ERROR_VALUES = values({
  '"title"': "Lines above the names of the columns",
  '"rows"': "Rows with too many or too few fields",
  '"names"': "Columns with no name, or with the same name",
  '"missing"': 'Words that mean "missing"',
  '"numbers"': "Numbers with other marks, currency signs or percent signs",
  '"units"': "Units written beside the numbers",
  '"dates"': "Dates written in several ways",
  '"booleans"': "Several words for true and false",
});

export const NUMBER_MARKS: ApiItem[] = [
  req("decimal", '"." | ","', "The decimal mark", values({ '"."': "`3.14`", '","': "`3,14`" })),
  opt("thousands", "string | null", "the one found", "The thousands separator. `null`: none"),
];

const MARK = values({ '"."': "`3.14`", '","': "`3,14`" });
export const FIX_STEP: ApiItem[] = [
  req("op", "string", "What the step does, and the fields it reads", values({
    '"dropTitle"': "Removes the lines above the names. Reads **lines**",
    '"ragged"': "Repairs the rows with a wrong number of fields. Reads **mode**",
    '"renameHeaders"': "Gives a name of its own to each column",
    '"unifyMissing"': "Turns words into missing values. Reads **tokens** and **column**",
    '"normalizeNumbers"': "Writes the numbers with a point and no separator. Reads **column**, **decimal**, **thousands** and **mixed**",
    '"toNumber"': "The same, and a cell that is not a number becomes missing. Reads the same fields",
    '"toDecimal"': "Reads the column as decimal numbers. Reads **column**",
    '"toText"': "Reads the column as text. Reads **column**",
    '"convertUnits"': "Converts the numbers to one unit. Reads **column**, **units**, **decimal** and **thousands**",
    '"unifyDates"': "Writes the dates as `2024-12-31`. Reads **column** and **format**",
    '"unifyBooleans"': "Writes true and false. Reads **column**, **trueTokens** and **falseTokens**",
    '"editCell"': "Writes one cell. Reads **row**, **column** and **value**",
  })),
  opt("column", "string | null", undefined, 'The column. `null`, for `"unifyMissing"`: every column'),
  opt("lines", "number", undefined, "How many lines to remove"),
  opt("mode", '"pad" | "drop" | "join"', undefined, "What to do with these rows", values({ '"pad"': "Complete the short ones with missing values", '"drop"': "Remove them", '"join"': "Join the extra fields into the last column" })),
  opt("tokens", "string[]", undefined, 'The words that mean "missing"'),
  opt("decimal", '"." | ","', undefined, "The decimal mark", MARK),
  opt("thousands", "string | null", undefined, "The thousands separator. `null`: none"),
  opt("mixed", "true", undefined, "The column holds numbers written in both ways: each one is read by itself"),
  opt("units", "Record<string, number>", undefined, "What each unit is worth: `{ kg: 1, lb: 0.4536 }`"),
  opt("format", "DateFormatId", undefined, "How the dates are written", DATE_FORMAT_VALUES),
  opt("trueTokens, falseTokens", "string[]", undefined, "The words that mean true, and false"),
  opt("row", "number", undefined, "The data row, from 1"),
  opt("value", "string", undefined, "What to write"),
];

export const FIX_OPTIONS: ApiItem[] = [
  opt("ignore", "FixableError[]", "[]", "The errors to leave as they are", { detail: "The same error can't be both here and given a value below.", ...FIXABLE_ERROR_VALUES }),
  opt("title", "number", "the lines found", "How many lines to remove above the names of the columns", { detail: "A whole number ≥ 0. Empty lines don't count." }),
  opt("rows", '"pad" | "drop" | "join"', '"join" when a row is too long, else "pad"', "Rows with more or fewer fields than there are names", {
    ...values({
      '"pad"': "A short row is completed with missing values",
      '"drop"': "The row is removed",
      '"join"': "The extra fields are joined into the last column; a short row is completed",
    }),
    detail: 'An extra field that holds a value is never lost: `"pad"` joins it too.',
  }),
  opt("missing", "string[]", "the words found", 'The words that mean "missing"', {
    detail: "Your list replaces the default one: `[\"NA\", \"unknown\"]`.\n\nBy default: `NA`, `N/A`, `n/a`, `na`, `NaN`, `nan`, `null`, `NULL`, `Null`, `-`, `--`, `?`, `#N/A` and `<NA>` everywhere; `none`, `missing` and `unknown` in a column of numbers or dates only.",
  }),
  opt("numbers", "NumberMarks | Record<string, NumberMarks>", "the marks found in each column", "The decimal mark and the thousands separator", { detail: 'For the whole table, `{ decimal: "," }`, or by column, `{ price: { decimal: ",", thousands: "." } }`.', children: NUMBER_MARKS }),
  opt("units", "UnitChoice | Record<string, UnitChoice>", "a column with several units stays a text", "The units written beside the numbers", {
    detail: '- One unit: `"kg"`.\n- Several, each in its own columns: `["kg", "cm"]`.\n- Several in the same column, with what each is worth: `{ kg: 1, lb: 0.4536 }`. The unit worth 1 is that of the result.\n- By column: `{ weight: { kg: 1, lb: 0.4536 }, size: "cm" }`.\n\nA number without a unit is read in the unit of the result; `""` gives it another value.',
  }),
  opt("dates", "DateFormatId | Record<string, DateFormatId>", "found in the column", "How the dates are written", { ...DATE_FORMAT_VALUES, detail: 'For the whole table, `"MM/DD/YYYY"`, or by column, `{ signup_date: "MM/DD/YYYY" }`. A date that this format can\'t read, but that reads in one way only, is still read.' }),
  opt("booleans", "BooleanWords | Record<string, BooleanWords>", "the usual words", "The words that mean true and false", {
    detail: "For the whole table, your words are added to the usual ones. By column, `{ active: { trueTokens, falseTokens } }`, only yours count.\n\nThe usual words: true, yes, y, t, 1, oui, vrai, and false, no, n, f, 0, non, faux, in small or capital letters.",
    children: WORDS,
  }),
  opt("steps", "FixStep[] | string", undefined, "Do these steps again, instead of looking for the errors", { detail: "The steps of an earlier repair, or the path of the file that **saveFixScript** wrote. Only **into** can be given with it.", children: FIX_STEP }),
  opt("into", '"same" | "new"', '"same"', "When you give a `Dataset`: where the result goes", values({ '"same"': "The same dataset gets a new version", '"new"': "A new dataset; yours stays as it was" })),
];

export const FIX_PROBLEM: ApiItem[] = [
  field("error", "FixableError", "The error", FIXABLE_ERROR_VALUES),
  field("column", "string | null", "The column; null for an error of the whole table"),
  field("text", "string", "What was found and, when the repair may not be right, what to give"),
  field("fixed", "boolean", "Whether it was repaired", values({ true: "It was", false: "It was not: **ignore** names it, or only you can decide" })),
  field("toCheck", "boolean", "Whether to check the repair", values({ true: "The file doesn't say enough: the repair is a guess", false: "The file left no doubt" })),
];

export const FIX_SCRIPT_FILE: ApiItem[] = [
  field("format", '"spinoml-fix-script"', "The kind of file", values({ '"spinoml-fix-script"': "The only value" })),
  field("formatVersion", "string", "The version of the format"),
  field("name", "string", "The script's name"),
  field("datasetName", "string | null", "The dataset it was made for"),
  field("steps", "FixStep[]", "Its steps", { children: FIX_STEP }),
  field("createdAt", "string | undefined", "When it was made (ISO 8601)"),
];

export const FIX_REPORT: ApiItem[] = [
  field("ok", "true", "Always true: a repair that fails throws `FixFailedError`"),
  field("problemsFound", "FixProblem[]", "The errors found, in the order of the repairs", { children: FIX_PROBLEM }),
  field("stepsApplied", "FixStep[]", "The steps that ran", { children: FIX_STEP }),
  field("notes", "object[]", "What was removed, renamed or joined, and the cells that a step could not read", {
    children: [
      field("step", "number", "The position of the step, from 0"),
      field("column", "string | null", "The column"),
      field("row", "number | null", "The data row, from 0"),
      field("value", "string", "What the cell held"),
      field("message", "string", "What was done"),
    ],
  }),
  field("outputFile", "string | null", "The path of the file written, or null"),
  field("dataset", "Dataset", "The repaired dataset"),
  field("fixScript", "FixScriptFile", "The steps as a script, to do them again with **steps**", { children: FIX_SCRIPT_FILE }),
  M("saveFixScript", "saveFixScript(file: string): Promise<string>", "Write **fixScript** as a JSON file; gives the path written"),
];

// ── Training ──────────────────────────────────────────────────────────────

export const PROTOCOL_VALUES = values({
  '"holdout"': "One training part, one test part. Reads **test**, **stratify**, **shuffle**",
  '"train_val_test"': "Also a validation part. Reads **validation**, **test**, **stratify**, **shuffle**",
  '"kfold"': "**nFolds** parts, and each one is the test part once. Reads **nFolds**, **shuffle**, **refit**",
  '"repeated_kfold"': "The same, **nRepeats** times with other parts. Reads **nFolds**, **nRepeats**, **refit**",
  '"stratified_kfold"': "As `\"kfold\"`, with the same share of each class in every part. Reads **nFolds**, **nRepeats**, **shuffle**, **refit**",
  '"group_kfold"': "As `\"kfold\"`, and the rows of a group stay together. Reads **nFolds**, **groupColumn**, **shuffle**, **refit**",
  '"temporal"': "Trains on the earliest rows, tests on the latest. Reads **test**, **timeColumn**",
  '"time_series_cv"': "The same, **nFolds** times. Reads **nFolds**, **timeColumn**, **refit**",
  '"none"': "No measure: the model learns from every row, and its scores are too optimistic. The default without a target",
});
export const PROTOCOL: ApiItem[] = [
  opt("kind", "ProtocolKind", '"holdout"', "The way to measure the model", { detail: `[How a model is measured](${docHref("models/evaluation")}) says when to choose each. An option that the chosen kind does not read is refused.`, ...PROTOCOL_VALUES }),
  opt("test", "number", "0.2", "The share of the rows in the test part", { detail: "Between 0 and 1, both excluded." }),
  opt("validation", "number", "0.15", 'The share of the rows in the validation part, for `"train_val_test"`', { detail: "Between 0 and 1, both excluded." }),
  opt("nFolds", "number", "5", "The number of parts of a cross-validation", { detail: "A whole number ≥ 2." }),
  opt("nRepeats", "number", '3 for `"repeated_kfold"`, 1 for `"stratified_kfold"`', "How many times the cross-validation is repeated, with other parts", { detail: "A whole number ≥ 1." }),
  opt("stratify", "boolean", "true", "Keep the same share of each class in every part. Only for a classification"),
  opt("shuffle", "boolean", "true", "Put the rows in a random order before the split"),
  opt("groupColumn", "string", 'the column with the role `"group"`', 'The column that says which rows belong together, for `"group_kfold"`'),
  opt("timeColumn", "string", 'the column with the role `"time"`', 'The column that gives the order in time, for `"temporal"` and `"time_series_cv"`'),
  opt("refit", "boolean", "true", "After a cross-validation, train the final model on every row"),
];

export const PERMUTATION_OPTIONS: ApiItem[] = [
  opt("nRepeats", "number", "5", "How many times each column is shuffled", { detail: "A whole number ≥ 1." }),
  opt("scoring", "string", '"auto"', "The score whose drop is measured", values({
    '"auto"': "R² for a regression, the accuracy for a classification",
    '"r2"': "R² (regression)",
    '"neg_mean_absolute_error"': "Minus the mean absolute error (regression)",
    '"neg_root_mean_squared_error"': "Minus the root mean squared error (regression)",
    '"accuracy"': "The accuracy (classification)",
    '"balanced_accuracy"': "The balanced accuracy (classification)",
    '"neg_log_loss"': "Minus the log-loss (classification, with probabilities)",
    '"roc_auc"': "The ROC AUC (two classes)",
  })),
  opt("seed", "string | number | bigint", "the seed of the training", "The seed of the shuffles: digits only"),
];

export const TRAINING_PROGRESS: ApiItem[] = [
  field("stage", "string", "What the training does now", values({
    '"pipeline"': "A step of the preparation",
    '"model"': "Inside one training of the model: trees, stages or epochs",
    '"fit"': "The trainings of the model: **done** counts those that are finished. A cross-validation has several",
    '"refit"': "The final model is trained on every row",
    '"search"': "A candidate of a search is finished",
    '"done"': "Everything is finished",
  })),
  field("done", "number", "How much of this stage is done. Each stage counts for itself: in a cross-validation, `model` starts again at each training"),
  field("total", "number", "How much this stage has to do: `100 * done / total` is its percentage"),
  field("label", "string | undefined", "A detail to show, such as the name of the step"),
];

const SEED = "string | number | bigint";
export const TRAIN_OPTIONS: ApiItem[] = [
  opt("task", '"auto" | "regression" | "classification"', '"auto"', "What the target holds", {
    ...values({ '"auto"': "Decided by the type of the target and by the model", '"regression"': "Quantities", '"classification"': "Classes" }),
    detail: "A column of whole numbers can hold a quantity or a class. A regressor or a classifier decides by itself; only `MLP` needs the choice.",
  }),
  opt("features", "{ include: Array<string | number> } | { exclude: Array<string | number> }", 'every column with the role `"feature"`', "The columns the model learns from", {
    children: [opt("include", "Array<string | number>", undefined, "Only these columns: names, or numbers from 0"), opt("exclude", "Array<string | number>", undefined, "Every feature but these. Give **include** or **exclude**, not both")],
  }),
  opt("validationData", "string | Dataset", undefined, "Measure the model on this dataset instead of splitting", { detail: "A `Dataset`, or the path of a file, with the columns of the training data. Give it as it was imported: it is prepared by the steps of the training, with the values learned on the training data. Data that look already prepared are refused." }),
  opt("protocol", "ProtocolOptions", '20 % of the rows, or `"none"` without a target', "How the model is measured", { children: PROTOCOL }),
  opt("seed", SEED, '"0"', "The seed of the split and of the steps of the script", { detail: "Digits only; the same seed gives the same split. A model that draws random numbers (`RandomForestClassifier`, `KMeans`, `MLP`…) has its own **seed**, among its parameters." }),
  opt("baselines", "boolean", "true", "Also measure a model that learns nothing, on the same rows", { detail: "It always answers the mean, or the most frequent class. A model worth keeping does better: see **baselineSummary** of the result." }),
  opt("permutationImportance", "boolean | object | null", "null", "Measure how much the model uses each column", {
    ...values({ true: "With the settings below by default", false: "Not computed", null: "Not computed" }),
    detail: "The values of a column are shuffled, and the drop of the score is measured on rows the model has not seen. The result is in **permutationImportance**.",
    children: PERMUTATION_OPTIONS,
  }),
  opt("script", "DataScript | string | object", undefined, "The preparation of the data, learned again inside every training part", { detail: `A \`DataScript\`, the path of its file, or its object. The model keeps its steps, with the values that they learned, and applies them to new rows: see [Give new data as they are](${docHref("models/predictions", "what-to-give")}). When the dataset went through other steps before, the model keeps them too.` }),
  opt("config", "string | object", undefined, "The settings of an earlier training, applied first", { detail: "What `result.saveTrainingConfig` wrote (a path), or what `result.toTrainingConfig()` gives. The options you write win over it. The settings of the model are not in it: `model.saveConfig` writes them." }),
  opt("signal", "AbortSignal", undefined, "Stops the training when it is aborted", { detail: "The run then throws `CancelledError`." }),
  opt("onProgress", "(progress: TrainingProgress) => void", undefined, "A function called with the progress", { detail: 'The same as `run.on("progress", …)`.', children: TRAINING_PROGRESS }),
];

export const CHECKPOINT_OPTIONS: ApiItem[] = [
  opt("everyEpochs", "number", "0", "Write a file every this many epochs. 0: only when the training is paused"),
  opt("directory", "string", undefined, "The folder of the files. It is made when it does not exist"),
  opt("fileName", "string", "`<label>_fit<k>_epoch<e>_checkpoint.json`", "One name for every file: each one then replaces the last"),
];
export const LIFECYCLE_OPTIONS: ApiItem[] = [
  opt("checkpoint", "CheckpointOptions", undefined, "Write the state of the training to files. Only for an `MLP` trained in epochs", { children: CHECKPOINT_OPTIONS }),
  opt("resumeFrom", "string | object", undefined, "Continue a training from its file, or from its object", { detail: "The model, the data, the target and the options must be the same: otherwise, `CheckpointMismatchError`." }),
];

export const METRIC_SUMMARY: ApiItem[] = [
  field("mean", "number | null", "The mean over the fits. With a single fit, the value itself"),
  field("std", "number | null", "The standard deviation over the fits; null with a single fit"),
  field("min", "number | null", "The smallest value"),
  field("max", "number | null", "The largest value"),
  field("n", "number", "The number of fits"),
];

// ── Predictions ───────────────────────────────────────────────────────────

export const PREDICT_OPTIONS: ApiItem[] = [
  opt("threshold", "number", "the model's (0.5)", "Two classes: the probability above which the positive class is predicted", { detail: "Between 0 and 1. A lower one finds more positive cases, and gives more false alarms." }),
  opt("seed", SEED, '"0"', "Written in **metadata**. No prediction draws random numbers"),
  opt("dataState", '"raw" | "preprocessed"', undefined, "Whether the rows are already prepared. Give it only when an error asks for it", {
    ...values({ '"raw"': "The rows are as they were before the preparation: the model prepares them. The default for plain objects", '"preprocessed"': "The rows are already prepared: the model takes them as they are" }),
    detail: `SpinoML usually finds out by itself: see [No step is applied twice](${docHref("models/predictions", "preprocessing")}).`,
  }),
  opt("extrapolation", "boolean", "true", "Look for the rows unlike those the model learned from", { detail: "`false` is faster, and **extrapolation** is then null in the output." }),
  opt("metrics", "boolean", "true", "Compute the metrics when the rows hold the target", { detail: "`false` skips them." }),
  opt("signal", "AbortSignal", undefined, "Stops the prediction when it is aborted: it then throws `CancelledError`"),
];

export const MODEL_IDENTITY: ApiItem[] = [
  field("fileName", "string | null", "The name of the model's file; null when it was never saved or loaded"),
  field("modelType", "string", "The algorithm, for example `random_forest_classifier`"),
  field("modelFingerprint", "string | null", "`sha256:` and the SHA-256 of the file: the same for the same file"),
];

export const METRIC_VIEW: ApiItem[] = [
  field("label", "string", "The metric's name, to show"),
  field("value", "number | null", "Its value; null when it can't be computed"),
  field("direction", '"higher" | "lower" | "none"', "Which values are better", DIRECTION_VALUES),
  field("ci", "object | null", "Its confidence interval, when there is one", {
    children: [field("low", "number", "The lower limit"), field("high", "number", "The upper limit"), field("method", "string", "How it was computed", values({ '"wilson"': "A formula, for a share such as the accuracy", '"bootstrap"': "From many random draws of the rows" })), field("level", "number", "Its level: 0.95 is 95 %")],
  }),
  field("note", "string | null", "Why the value or its interval is missing"),
];

export const EXTRAPOLATION: ApiItem[] = [
  field("outOfRange", "string[][]", "For each row, the columns whose value is outside the range seen in training"),
  field("mahalanobisPercentile", "number[]", "For each row, how far it is from the training rows as a whole: 99 means farther than 99 % of them"),
  field("flagged", "boolean[]", "For each row, whether it is unusual: treat its prediction with caution"),
  field("summary", "object", "The totals", { children: [field("rowsOutOfRange", "number", "Rows with a value outside the range"), field("rowsBeyondP99", "number", "Rows farther than 99 % of the training rows"), field("perFeature", "Record<string, number>", "For each column, the rows outside its range")] }),
];

const METADATA: ApiItem[] = [
  field("datasetFingerprint", "string", "The fingerprint of the data"),
  field("datasetFileName", "string | null", "The name of the data's file"),
  field("datasetFileSha256", "string | null", "The SHA-256 of that file"),
  field("createdAt", "string", "When the prediction was made (ISO 8601)"),
  field("spinomlVersion", "string", "The version of the package"),
  field("engineVersion", "string", "The version of the engine"),
  field("seed", "string", "The seed given"),
  field("threshold", "number | null", "The threshold used"),
  field("rowSelection", "RowSelection", "The rows asked for"),
  field("preprocessing", "object | null", "What was done with the preparation of the model; null when it has none", {
    children: [
      field("mode", '"apply" | "skip"', "Whether it was applied", values({ '"apply"': "The rows went through it", '"skip"': "The rows were already prepared" })),
      field("why", "string", "How it was decided", values({
        '"same_run"': "The same steps prepared the rows, with the same values: those of the run that made the training data",
        '"first_steps"': "The rows went through the first steps of the preparation only, and the others were applied",
        '"training_data"': "They are the very data the training started from",
        '"raw_columns"': "The rows are as they were before the preparation: their columns, or their values, say it",
        '"dataState"': "You said it, or the rows are plain objects",
      })),
      field("columns", "string[]", "The columns that decided it"),
    ],
  }),
];

const MODEL_OUTPUT_FIELDS: ApiItem[] = [
  field("predictions", "Array<number | string | boolean>", "One prediction for each row: a number, a class, the number of a cluster, or −1 for an anomaly and 1 for a normal row"),
  field("proba", "number[][] | null", "Classification: for each row, the probability of each class, in the order of **classLabels**"),
  field("classLabels", "string[] | null", "Classification: the classes"),
  field("scores", "number[] | null", "Isolation forest: the anomaly scores (higher is more unusual). K-means: the distances to the centres"),
  field("thresholdApplied", "number | null", "Two classes: the threshold used"),
  field("positiveClass", "string | null", "Two classes: the positive class, whose probability is compared with the threshold"),
  field("extrapolation", "object | null", "The rows unlike those of the training", { children: EXTRAPOLATION }),
  field("metrics", "object", "The metrics, when the rows hold the true values", {
    children: [
      field("status", '"computed" | "skipped" | "no_ground_truth" | "not_applicable" | "unavailable"', "Whether there are metrics", values({
        '"computed"': "Yes: they are in **values**",
        '"skipped"': "You gave `metrics: false`",
        '"no_ground_truth"': "The rows do not hold the target",
        '"not_applicable"': "The model has no target",
        '"unavailable"': "They could not be computed: **reason** says why",
      })),
      field("reason", "string | null", "Why there are none"),
      field("n", "number | null", "The number of rows measured"),
      field("values", "Record<string, MetricView> | null", "Each metric, by its id", { children: METRIC_VIEW }),
    ],
  }),
  field("rowIndexes", "number[]", "For each prediction, its row in the data, from 0"),
  field("droppedRows", "number[]", "The rows that the preparation removed: they have no prediction"),
  field("modelIdentity", "ModelIdentity", "Which model made the predictions", { children: MODEL_IDENTITY }),
  field("metadata", "object", "Where the predictions come from: data, time, versions, settings", { children: METADATA }),
  field("warnings", "string[]", "Messages to read"),
  field("embeddedPreprocessing", "boolean", "Whether the model holds a preparation"),
];
export const MODEL_OUTPUT_JSON: ApiItem[] = [field("formatVersion", "string", "The version of this description"), ...MODEL_OUTPUT_FIELDS];
export const MODEL_OUTPUT: ApiItem[] = [
  ...MODEL_OUTPUT_FIELDS,
  M("saveCsv", "saveCsv(file: string): Promise<string>", "Write the predictions as a CSV file"),
  M("saveOutputs", "saveOutputs(file: string): Promise<string>", "Write the predictions as a file that `Chart.create` reads (**outputsFile**)"),
  M("toCsvText", "toCsvText(): string", "The text that **saveCsv** writes"),
  M("toOutputsJson", "toOutputsJson(): string", "The text that **saveOutputs** writes"),
  M("toJSON", "toJSON(): ModelOutputJson", "The fields above as plain JSON, to send to a page. `NaN` and infinite numbers become null"),
  M("toDataset", "toDataset(): Promise<Dataset>", "The rows with the predictions as new columns: `predicted_<target>` and the probabilities, or the cluster, or the anomaly label and score"),
];

// ── Descriptions ──────────────────────────────────────────────────────────

/** The settings of a model or an operation (`describeModel`, `describeOperation`). */
export const PARAMETER_INFO: ApiItem[] = [
  field("name", "string", "The name of the setting"),
  field("label", "string", "Its name, to show"),
  field("help", "string | null", "What it does; null when the label says it all"),
  field("type", "string", "What it takes", values({
    '"number"': "A number",
    '"int"': "A whole number",
    '"bool"': "true or false",
    '"enum"': "One of **choices**",
    '"string"': "A text",
    '"list"': "A list, whose values have the type **items**",
    '"seed"': "Digits",
    '"column"': "The name of a column",
    '"columns"': "A list of names of columns",
    '"dataset"': "A `Dataset`",
    '"datasets"': "A list of `Dataset`",
  })),
  field("default", "unknown", "Its value when you leave it out"),
  field("choices", "Array<string | number | boolean | null> | null", "The accepted values; null when it is not a choice"),
  field("min, max", "number | null", "Its limits; null: none"),
  field("exclusiveMin, exclusiveMax", "boolean", "true: the limit itself is refused"),
  field("nullable", "boolean", "Whether `null` is accepted"),
  field("items", '"number" | "string" | null', "The type of the values of a list", values({ '"number"': "Numbers", '"string"': "Texts", null: "It is not a list" })),
  field("dependsOn", "object | null", "It is used only when another setting has one of these values", { children: [field("name", "string", "The other setting"), field("values", "unknown[]", "Its values")] }),
  field("basic", "boolean", "true: one of the settings to show first in a form"),
];

/** Rows given as plain objects. */
export const ROWS_DETAIL =
  "`{ column_name: value }`, as `JSON.parse` gives them. A value is a string, a number, a bigint, a boolean, a `Date` or null. `null`, `undefined`, `NaN`, an empty string and an absent key are missing values. A key written in another way (`Income` for `income`) is refused.";

/** `TrainedModel.inputSchema()`. */
export const INPUT_COLUMN: ApiItem[] = [
  field("name", "string", "The column's name"),
  field("type", "StoredColumnType", "Its type", COLUMN_TYPE_VALUES),
  field("nullable", "boolean", "Whether the value can be missing: the preparation of the model then fills it"),
  field("categories", "string[] | null", "The values seen in training; null when it is not a category"),
  field("min, max", "number | null", "The range seen in training: a value outside is accepted, and flagged. null for a column that the preparation changes"),
];
export const INPUT_SCHEMA: ApiItem[] = [
  field("formatVersion", '"1.0.0"', "The version of this description", values({ '"1.0.0"': "The only version" })),
  field("algorithmId", "string", "The algorithm, for example `logistic_regression`"),
  field("task", "string | null", "The task", TASK_VALUES),
  field("target", "string | null", "The column that is predicted: a row does not need it"),
  field("columns", "InputColumn[]", "The columns that a row must hold", { children: INPUT_COLUMN }),
];

export const EXPORT_SETTINGS: ApiItem[] = [
  opt("widthMm", "number", "the chart's own", "The width in millimetres", { detail: "Common widths of a column in a journal: 85, 114 or 174." }),
  opt("heightMm", "number", "the chart's own", "The height in millimetres"),
  opt("fontSize", "number", "the chart's own", "The size of the text in points"),
  opt("scale", "number", "4", "PNG and PDF: how many pixels for one CSS pixel. More is sharper, and heavier"),
  opt("dpi", "number", undefined, "PNG and PDF: the same choice in dots per inch, instead of **scale**. 300 is usual for print"),
];

export const LINK = {
  dataScript: docHref("data/DataScript"),
  dataset: docHref("data/Dataset"),
  model: docHref("models/Model"),
  trainingRun: docHref("models/TrainingRun"),
  trainingResult: docHref("models/TrainingResult"),
  trainedModel: docHref("models/TrainedModel"),
  chart: docHref("charts/Chart"),
  errors: docHref("spinoml/errors"),
};

/** The columns that the models of the examples read: the other columns of customers.csv hold texts and dates. */
export const FEATURES = 'const features = { include: ["age", "visits", "purchases"] };';
