/**
 * The named types of the package, one page each (`spinoml › Types`): the types shown everywhere in the
 * Documentation link to them. The lists of fields and values are those of the pages that use them.
 */
import { docHref } from "../../pages/docs/reference";
import * as S from "./shared";
import { OUTPUT_MODE_VALUES, RUN_OPTIONS, SCRIPT_FILE, SCRIPT_OUTPUT, STEP_VIEW, VALIDATION_REPORT } from "./pages-data";
import { CONFIGURE_OPTIONS, VERSION_INFO } from "./pages-root";
import * as M from "./pages-models";
import { CHART_DOCUMENT, CHART_JSON, CHART_KIND_INFO, CONTEXT, FORMAT_VALUES, REQUEST } from "./pages-charts";
import { field, leaf, opt, section, values, type ApiItem, type DocNode, type ValueDoc } from "./model";

interface TypeDoc {
  group: string;
  summary: string;
  /** Markdown, after the summary. */
  more?: string;
  values?: ValueDoc[];
  children?: ApiItem[];
}

const DATA = "Data";
const SCRIPTS = "Scripts";
const FIX = "fixData";
const MODELS = "Training";
const PREDICT = "Predictions";
const CHARTS = "Charts";
const at = (path: string, name: string) => `[${name}](${docHref(path)})`;

export const TYPES: Record<string, TypeDoc> = {
  // ── Runtime ──
  ConfigureOptions: { group: "Runtime", summary: "The settings of the worker threads", children: CONFIGURE_OPTIONS },
  VersionInfo: { group: "Runtime", summary: "The versions that run", children: VERSION_INFO },

  // ── Data ──
  Role: { group: DATA, summary: "How a training uses a column", more: `Set it with ${at("data/Dataset/setRoles", "setRoles")}, or with **roles** when you read a file.`, values: S.ROLE_VALUES.values },
  StoredColumnType: { group: DATA, summary: "The type of a column", more: `It is detected when the file is read. Choose it yourself with **columns** of ${at("data/Dataset/load", "load")}, or **types** of ${at("data/Dataset/fromRows", "fromRows")}.`, values: S.COLUMN_TYPE_VALUES.values },
  DatasetColumn: { group: DATA, summary: "A column of a dataset", children: S.COLUMN },
  DatasetVersion: { group: DATA, summary: "A version of a dataset", children: [field("version", "number", "Its number: 1 when the data were read"), field("fingerprint", "string", "Its fingerprint"), field("madeBy", "string | null", "What made it; null for the file that was read")] },
  DatasetLoadOptions: { group: DATA, summary: "How a file is read", children: S.LOAD_OPTIONS },
  RowsOptions: {
    group: DATA,
    summary: "How rows in memory become a dataset",
    children: [
      opt("name", "string", '"dataset.csv"', "The dataset's name"),
      opt("types", "Record<string, StoredColumnType>", undefined, "The type of some columns, instead of the detected one", S.COLUMN_TYPE_VALUES),
      opt("roles", "Record<string, Role>", undefined, "The role of some columns, by name", S.ROLE_VALUES),
      opt("target", "string", undefined, 'The column to predict: it gets the role `"target"`'),
      opt("idColumn", "string", undefined, 'The column that identifies the rows: it gets the role `"id"`'),
    ],
  },
  ColumnTypeOption: { group: DATA, summary: "The type you choose for a column", children: S.COLUMN_TYPE_OPTION },
  ImportEncoding: { group: DATA, summary: "The character encoding of a file", values: S.ENCODING_VALUES.values },
  DateFormatId: { group: DATA, summary: "How dates are written", values: S.DATE_FORMAT_VALUES.values },
  ThousandsSeparator: { group: DATA, summary: "The thousands separator of the numbers", values: values({ '","': "`1,234`", '"."': "`1.234`", '" "': "`1 234`", '"\'"': "`1'234`", null: "None" }).values },
  BooleanTokens: { group: DATA, summary: "The words read as true and false", children: S.BOOLEAN_WORDS },
  NumericAffix: { group: DATA, summary: "The text around the numbers of a column", children: S.NUMERIC_AFFIX },
  Row: { group: DATA, summary: "A row given as a plain object", more: S.ROWS_DETAIL },
  RowValue: { group: DATA, summary: "A value of a row that you give", more: "A string, a number, a bigint, a boolean, a `Date` or null. `null`, `undefined`, `NaN` and an empty string are missing values." },
  CellValue: { group: DATA, summary: "A value of a dataset that you read", more: 'A string, a number, a boolean or null (missing). A date is a text, `"2024-12-31"`, and so is a whole number beyond ±2^53, to stay exact.' },
  RowSelection: { group: DATA, summary: "Which rows", more: S.ROW_SELECTION.detail!, children: S.ROW_SELECTION_FIELDS },
  ColumnSelectorInput: { group: DATA, summary: "Which columns a step works on", more: S.COLUMN_SELECTOR_DETAIL, children: S.COLUMN_SELECTOR_FIELDS },
  ColumnRule: { group: DATA, summary: "A rule that chooses columns by what they are", children: S.COLUMN_RULE },
  TypeGroup: { group: DATA, summary: "A type of column, or a group of types", values: S.COLUMN_RULE.find((x) => x.name === "types")!.values! },
  CsvOptions: { group: DATA, summary: "How a CSV file is written", children: S.CSV_OPTIONS },
  SchemaDiffResult: { group: DATA, summary: "The differences between two datasets", more: `Given by ${at("data/Dataset/compare", "compare")}, whose page has its fields.` },
  DatasetProfile: { group: DATA, summary: "The statistics of a dataset", children: S.PROFILE },
  ProfileSummaryRow: { group: DATA, summary: "The statistics of a column", children: S.PROFILE_SUMMARY_ROW },
  CorrelationResult: { group: DATA, summary: "The correlations of the numeric columns", children: S.CORRELATION_RESULT },
  PrintDatasetOptions: { group: DATA, summary: "How a dataset is printed", children: S.PRINT_OPTIONS },
  PrintProfileOptions: { group: DATA, summary: "How a profile is printed", children: S.PROFILE_PRINT_OPTIONS },
  DatasetDescription: { group: DATA, summary: "A dataset at a glance", more: `Given by ${at("data/describeDataset", "describeDataset")}, whose page has its fields.` },
  ParameterInfo: { group: DATA, summary: "A setting of a model or of an operation, described", children: S.PARAMETER_INFO },
  OperationSummary: { group: DATA, summary: "An operation, in a few words", more: `Given by ${at("data/listOperations", "listOperations")}, whose page has its fields.` },
  OperationInfo: { group: DATA, summary: "An operation and its settings", more: `Given by ${at("data/describeOperation", "describeOperation")}, whose page has its fields.` },

  // ── Scripts ──
  ScriptOutput: { group: SCRIPTS, summary: "What a script gives: the whole dataset, or its parts", children: SCRIPT_OUTPUT },
  OutputMode: { group: SCRIPTS, summary: "The parts that a script gives", values: OUTPUT_MODE_VALUES.values },
  StepView: { group: SCRIPTS, summary: "A step of a script", children: STEP_VIEW },
  RunOptions: { group: SCRIPTS, summary: "How a script runs", children: RUN_OPTIONS },
  ValidationReport: { group: SCRIPTS, summary: "What is wrong in a script, for these data", children: VALIDATION_REPORT },
  SplitDatasets: { group: SCRIPTS, summary: "The parts of a dataset", children: S.SPLIT_DATASETS },
  StepOutput: { group: SCRIPTS, summary: "The dataset after a step", children: S.STEP_OUTPUT },
  ScriptFile: { group: SCRIPTS, summary: "The object of a script's file", children: SCRIPT_FILE },

  // ── fixData ──
  FixOptions: { group: FIX, summary: "What `fixData` does with each error", children: S.FIX_OPTIONS },
  FixableError: { group: FIX, summary: "An error that `fixData` repairs", values: S.FIXABLE_ERROR_VALUES.values },
  NumberMarks: { group: FIX, summary: "The marks of the numbers", children: S.NUMBER_MARKS },
  UnitChoice: { group: FIX, summary: "The units written beside the numbers", more: S.FIX_OPTIONS.find((x) => x.name === "units")!.detail! },
  BooleanWords: { group: FIX, summary: "The words of true and false", children: S.BOOLEAN_WORDS },
  FixReport: { group: FIX, summary: "What `fixData` found and did", children: S.FIX_REPORT },
  FixProblem: { group: FIX, summary: "An error found by `fixData`", children: S.FIX_PROBLEM },
  FixStep: { group: FIX, summary: "A step of a repair", children: S.FIX_STEP },
  FixScriptFile: { group: FIX, summary: "The steps of a repair, to do them again", children: S.FIX_SCRIPT_FILE },

  // ── Training ──
  TrainOptions: { group: MODELS, summary: "How a model is trained and measured", children: S.TRAIN_OPTIONS },
  TrainLifecycleOptions: { group: MODELS, summary: "How a training is saved on the way, and continued", children: S.LIFECYCLE_OPTIONS },
  ProtocolOptions: { group: MODELS, summary: "How a model is measured", children: S.PROTOCOL },
  ProtocolKind: { group: MODELS, summary: "The way to measure a model", values: S.PROTOCOL_VALUES.values },
  CheckpointOptions: { group: MODELS, summary: "When and where the state of a training is written", children: S.CHECKPOINT_OPTIONS },
  TrainingProgress: { group: MODELS, summary: "How far a training is", children: S.TRAINING_PROGRESS },
  TrainingCheckpointInfo: { group: MODELS, summary: "Where a training stands at a checkpoint", children: M.CHECKPOINT_INFO },
  TrainingEvents: { group: MODELS, summary: "The events of a training, and their values", children: M.EVENTS },
  RunState: { group: MODELS, summary: "Where a training or a search stands", values: M.RUN_STATE_VALUES.values },
  PreflightReport: { group: MODELS, summary: "What would stop a training", children: M.PREFLIGHT },
  SearchOptions: { group: MODELS, summary: "How the best settings are searched", children: M.SEARCH_OPTIONS },
  SearchRange: { group: MODELS, summary: "The values to try for a setting", children: M.SEARCH_RANGE },
  SearchResult: { group: MODELS, summary: "What a search found", children: M.SEARCH_RESULT },
  SearchTrialView: { group: MODELS, summary: "A candidate of a search", children: M.SEARCH_TRIAL },
  AlgorithmInfo: { group: MODELS, summary: "An algorithm, in a few words", children: M.ALGORITHM_INFO },
  ModelInfo: { group: MODELS, summary: "A model and its settings", more: `Given by ${at("models/describeModel", "describeModel")}, whose page has its fields.` },
  MetricInfo: { group: MODELS, summary: "A metric, with its formula", more: `Given by ${at("models/listMetrics", "listMetrics")}, whose page has its fields.` },
  MetricTask: { group: MODELS, summary: "A task that metrics measure", values: S.TASK_VALUES.values },
  MetricSummary: { group: MODELS, summary: "A metric over the trainings of a model", children: S.METRIC_SUMMARY },
  EvalSetView: { group: MODELS, summary: "A part measured: its predictions and its metrics", children: M.EVAL_SET },
  TrainingOutputSet: { group: MODELS, summary: "The predictions of a part", children: M.OUTPUT_SET },
  TrainingResultJson: { group: MODELS, summary: "The result of a training as plain JSON", more: `The properties of ${at("models/TrainingResult/instantiate", "TrainingResult")} with the same names, and **formatVersion**. It holds neither **model** nor **trainingProfile**.` },
  TrainingFilesInput: { group: MODELS, summary: "The files of a training", more: `The argument of ${at("models/TrainingResult/fromFiles", "fromFiles")}, whose page has its fields.` },
  TrainingFiles: { group: MODELS, summary: "A training read from its files", more: `Given by ${at("models/TrainingResult/fromFiles", "fromFiles")}, whose page has its fields.` },
  UploadedOutputSet: { group: MODELS, summary: "The predictions of a part, read from a file", children: M.UPLOADED_SET },

  // ── Predictions ──
  PredictOptions: { group: PREDICT, summary: "How a model predicts", children: S.PREDICT_OPTIONS },
  ModelOutput: { group: PREDICT, summary: "Predictions, and where they come from", children: S.MODEL_OUTPUT },
  ModelOutputJson: { group: PREDICT, summary: "Predictions as plain JSON", children: S.MODEL_OUTPUT_JSON },
  MetricView: { group: PREDICT, summary: "The value of a metric, with its interval", children: S.METRIC_VIEW },
  ModelIdentity: { group: PREDICT, summary: "Which model it is", children: S.MODEL_IDENTITY },
  ModelInputSchema: { group: PREDICT, summary: "What a row must hold for a model", children: S.INPUT_SCHEMA },
  InputColumn: { group: PREDICT, summary: "A column that a model reads", children: S.INPUT_COLUMN },
  ModelComparison: { group: PREDICT, summary: "The comparison of several models", more: `Given by ${at("models/compareModels", "compareModels")}, whose page has its fields.` },
  PredictionPair: { group: PREDICT, summary: "The comparison of two models", children: M.PAIR },
  RankingView: { group: PREDICT, summary: "The models in order, for each metric", children: M.RANKING },
  PredictionRunFile: { group: PREDICT, summary: "The object of a prediction run's file", more: `Made by ${at("models/PredictionRun/toJSON", "toJSON")} and read by ${at("models/PredictionRun/fromJSON", "fromJSON")}. It is made to be stored, not read by hand: use the properties of \`PredictionRun\`.` },

  // ── Charts ──
  ChartContextInput: { group: CHARTS, summary: "What a chart is drawn from", children: CONTEXT },
  ChartRequestInput: { group: CHARTS, summary: "The columns, the groups and the settings of a chart", children: REQUEST },
  ExportSettings: { group: CHARTS, summary: "The size and the resolution of a chart's file", children: S.EXPORT_SETTINGS },
  ChartFormat: { group: CHARTS, summary: "The format of a chart's file", values: FORMAT_VALUES.values },
  ChartJson: { group: CHARTS, summary: "A chart as plain JSON", children: CHART_JSON },
  ChartDocument: { group: CHARTS, summary: "What a chart is, to draw it again", children: CHART_DOCUMENT },
  ChartKindInfo: { group: CHARTS, summary: "A chart, and what it needs", children: CHART_KIND_INFO },
};

/** The page of a type; null for one that TypeScript or Node.js gives. */
export const typeHref = (name: string): string | null => (TYPES[name] ? docHref(`spinoml/types/${name}`) : null);

export const typesNode = (): DocNode =>
  section(
    "types",
    "Types",
    "The TypeScript types of the options and results",
    () => ({
      kind: "overview",
      importCode: `import type { TrainOptions, ModelOutput } from "spinoml";`,
      intro: "Every option object and every result of the package has a TypeScript type, exported by `spinoml` for your annotations. Each one has its page, with its fields or its accepted values. You only need them to name a type yourself: `Dataset.load(\"customers.csv\", { target: \"churned\" })` needs no import.",
      example: [`import { Dataset, type DatasetLoadOptions } from "spinoml";`, "", `const loadOptions: DatasetLoadOptions = { decimal: ",", target: "churned" };`, `const dataset = await Dataset.load("customers.csv", loadOptions);`, "console.log(dataset.columns);"].join("\n"),
    }),
    Object.entries(TYPES)
      .map(([name, x]) =>
        leaf(
          name,
          name,
          x.summary,
          () => ({
            kind: "type",
            importCode: `import type { ${name} } from "spinoml";`,
            intro: [`${x.summary}.`, x.more].filter(Boolean).join("\n\n"),
            blocks: [
              ...(x.children ? [{ id: "fields", title: "Fields", items: x.children }] : []),
              ...(x.values ? [{ id: "values", title: "Accepted values", intro: x.values.map((v) => `- \`${v.value}\`: ${v.doc}`).join("\n"), items: [] }] : []),
            ],
          }),
          x.group,
        ),
      ),
  );
