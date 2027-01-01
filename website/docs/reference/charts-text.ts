/**
 * The page of each chart: its category, when to use it, how to read it, what `chart.data` holds and
 * its example. `scripts/docs-charts.mjs` runs the examples and draws the pictures of the pages, so a
 * picture is always what its example draws.
 */
import { field, type ApiItem } from "./model";

export interface ChartText {
  category: string;
  title: string;
  /** One line: what it shows. */
  shows: string;
  when: string;
  read: string[];
  /** What it needs from the model or the data, beyond its columns. */
  needs?: string;
  data: ApiItem[];
  /** The example: the code after the imports, up to `chart`. */
  names: string;
  code: string[];
}

export const CHART_CATEGORIES: Array<{ id: string; title: string; summary: string; intro: string }> = [
  { id: "distributions", title: "Distributions", summary: "How the values of a column are spread", intro: "How the values of one column are spread: where most of them are, and which ones are far from the others." },
  { id: "relations", title: "Relations and trends", summary: "How two columns or more go together, and how a value changes", intro: "How columns go together, and how a value changes over the rows or over time." },
  { id: "counts", title: "Counts", summary: "How many rows in each category, and how many values are missing", intro: "How many rows there are in each category, and where values are missing." },
  { id: "classification", title: "Classification", summary: "How well a model predicts classes", intro: "How well a model predicts classes: its right and wrong answers, and the quality of its probabilities." },
  { id: "regression", title: "Regression", summary: "How far the predictions are from the true quantities", intro: "How far the predictions of a quantity are from the true values, and whether the errors follow a pattern." },
  { id: "explanation", title: "Understand a model", summary: "Which columns a model uses, and how", intro: "Which columns a model uses, how much, and in which direction." },
  { id: "training", title: "Training and evaluation", summary: "The metrics, the loss, and whether more data would help", intro: "The scores of a model, how its training went, and whether more data would help." },
  { id: "groups", title: "Clusters and anomalies", summary: "The groups and the unusual rows found without a target", intro: "What the models without a target found: groups of similar rows, and unusual rows." },
];

const LOAD = 'const dataset = await Dataset.load("customers.csv");';
const CLASSIFIER = [LOAD, 'const model = new LogisticRegression();', 'const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });'];
const REGRESSOR = [LOAD, 'const model = new LinearRegression();', 'const result = await model.train("spending", dataset, { features: { include: ["age", "visits", "purchases"] } });'];
const CLUSTERS = [LOAD, "const model = new KMeans({ nClusters: 3 });", 'const result = await model.train(null, dataset, { features: { include: ["visits", "purchases"] } });'];
const draw = (kind: string, ctx: string, request?: string) => `const chart = await Chart.create("${kind}", { ${ctx} }${request ? `, ${request}` : ""});`;

const SET = field("set", "string", "The rows drawn: `test`, `validation`, `train` or `out-of-fold`");
const PR_CURVE: ApiItem[] = [field("precision, recall", "number[]", "The two rates"), field("thresholds", "number[]", "The threshold of each point"), field("f1", "number[]", "The F1 of each threshold"), field("averagePrecision", "number", "The average precision: the area under the precision–recall curve")];
const BASE: ApiItem[] = [field("columnNames", "string[]", "The columns drawn"), field("datasetFingerprint", "string", "The fingerprint of the data")];

export const CHART_TEXTS: Record<string, ChartText> = {
  // ── Distributions ──
  histogram: {
    category: "distributions",
    title: "Histogram",
    shows: "How many rows fall in each range of values of a column",
    when: "To see the shape of a column of numbers: where most values are, whether there are two groups, and whether some values are far away.",
    read: ["Each bar is a range of values, and its height is the number of rows in it.", "A long tail on one side is common for incomes and prices: a [log](#/docs/preprocessing/transform/log) often helps a linear model.", "Two bumps often mean two kinds of rows mixed together."],
    data: [...BASE, field("binEdges", "number[]", "The limits of the bars"), field("counts", "number[]", "The number of rows in each bar"), field("binCount", "number", "The number of bars"), field("rule", "string", "How the number of bars was chosen")],
    names: "Dataset",
    code: [LOAD, draw("histogram", "dataset", '{ columns: ["income"] }')],
  },
  box_grouped: {
    category: "distributions",
    title: "Box plots",
    shows: "The median, the quartiles and the far values of a column, for each group",
    when: "To compare a column of numbers between groups, for example the spending of each plan.",
    read: ["The box holds the middle half of the rows, and the line inside is the median.", "The whiskers reach the last values within 1.5 times the height of the box.", "The points are the values beyond them: possible outliers, to look at before removing anything.", "With more than 50 groups, the first 50 are drawn: the title and the **warnings** of the chart say it."],
    data: [field("column", "string", "The column drawn"), field("by", "string | null", "The column of the groups"), field("groups", "string[]", "The groups drawn"), field("groupCount", "number", "How many groups the column has: the first 50 are drawn"), field("boxes", "object[]", "The box of each group", { children: [field("q1, q2, q3", "number", "The quartiles; **q2** is the median"), field("low, high", "number", "The ends of the whiskers"), field("outliers", "number[]", "The values beyond the whiskers"), field("n", "number", "The number of rows")] })],
    names: "Dataset",
    code: [LOAD, draw("box_grouped", "dataset", '{ columns: ["spending"], groupBy: "plan" }')],
  },
  // ── Relations ──
  scatter_trend: {
    category: "relations",
    title: "Scatter plot",
    shows: "One point for each row, placed by two columns; a color, a size and a trend line can be added",
    when: "To see how two columns of numbers go together, up to a few thousand rows. With more, the points cover each other: use [Hexagonal bins](#/docs/charts/relations/hexbin).",
    read: ["A cloud that rises or falls shows a relation; a round cloud shows none.", "A curve means that a straight line, or a linear regression, will miss something.", "With **colorBy**, see whether the groups are apart."],
    data: [
      field("xName, yName", "string", "The two columns"),
      field("x, y", "number[]", "The place of each point"),
      field("rowIndices", "number[]", "Its row in the data, from 0"),
      field("color", "object | null", "The column of the colors", { children: [field("name", "string", "The column"), field("labels", "string[] | undefined", "Its categories"), field("codes", "number[] | undefined", "The category of each point, as its position in **labels**"), field("values", "number[] | undefined", "For a column of numbers: its values")] }),
      field("size", "object | null", "The column of the sizes", { children: [field("name", "string", "The column"), field("values", "number[]", "Its value for each point")] }),
      field("trend", "object | null", "The line drawn", { children: [field("kind", "string", "`ols` or `lowess`"), field("x, y", "number[]", "Its points"), field("slope, intercept", "number | undefined", "A straight line: its slope, and its value at 0")] }),
      field("sampled", "boolean", "true: more than 5,000 rows, so a part of them is drawn, chosen with **seed**"),
    ],
    names: "Dataset",
    code: [LOAD, draw("scatter_trend", "dataset", '{ columns: ["visits", "purchases"], options: { colorBy: "plan", trend: "ols" } }')],
  },
  hexbin: {
    category: "relations",
    title: "Hexagonal bins",
    shows: "The number of rows in each small area, for two columns",
    when: "Instead of a scatter plot, when there are thousands of rows.",
    read: ["The darker a hexagon, the more rows it holds.", "Several dark areas often mean several kinds of rows."],
    data: [...BASE, field("centersX, centersY", "number[]", "The centre of each hexagon, 0 to 1 on each axis"), field("counts", "number[]", "Its number of rows"), field("hexRadius", "number", "The size of a hexagon"), field("nFinite", "number", "The rows drawn: those that have both values"), field("gridSize", "number", "The number of hexagons across"), field("xRange, yRange", "[number, number]", "The smallest and largest value of each column")],
    names: "Dataset",
    code: [LOAD, draw("hexbin", "dataset", '{ columns: ["visits", "purchases"] }')],
  },
  correlation_heatmap: {
    category: "relations",
    title: "Correlation matrix",
    shows: "The correlation of every pair of numeric columns",
    when: "To see at once which columns go together, before training a model.",
    read: ["1: the two columns rise together. −1: one falls when the other rises. Near 0: no simple relation.", "Two columns near 1 or −1 say nearly the same thing: [correlationFilter](#/docs/preprocessing/featureSelection/correlationFilter) removes one of them.", "A correlation does not say that one causes the other, and a curve can have a correlation of 0."],
    data: [...BASE, field("method", "string", "The coefficient"), field("matrix", "Array<Array<number | null>>", "The correlation of each pair"), field("pairwiseCounts", "number[][]", "The rows used for each pair"), field("undefinedReasons", "Array<Array<string | null>>", "Why one can't be computed")],
    names: "Dataset",
    code: [LOAD, draw("correlation_heatmap", "dataset", '{ columns: ["age", "income", "visits", "purchases", "spending"] }')],
  },
  line: {
    category: "relations",
    title: "Line",
    shows: "The values of one column or more, in the order of the rows or along another column",
    when: "For data in time: sales by day, a temperature by hour.",
    read: ["Look for a trend, for cycles, and for sudden changes.", "A gap in the line is a missing value."],
    data: [field("xName", "string", "The horizontal axis: a column, or `row`"), field("x", "number[]", "Its values; for dates, the milliseconds since 1970 (UTC)"), field("dates", "true | undefined", "Whether **x** holds dates"), field("series", "Array<{ name: string; y: Array<number | null> }>", "The values of each column"), field("rowIndices", "number[]", "The row of each point, from 0")],
    names: "Dataset",
    code: ['const dataset = await Dataset.load("sales.csv");', draw("line", "dataset", '{ columns: ["sales", "orders"], options: { xColumn: "day" } }')],
  },
  // ── Counts ──
  categorical_bars: {
    category: "counts",
    title: "Category counts",
    shows: "The number of rows of each category of a column, the most frequent first",
    when: "To see the categories of a column, and the rare ones.",
    read: ["The last bar, “Other”, holds the categories that are not drawn (**topN**).", "Many rare categories make many columns once encoded: [rareGroup](#/docs/preprocessing/otherEncodings/rareGroup) puts them together."],
    data: [...BASE, field("categories", "string[]", "The categories drawn"), field("counts", "number[]", "Their rows"), field("otherCount", "number", "The rows of the other categories"), field("topN", "number", "The number of categories asked for")],
    names: "Dataset",
    code: [LOAD, draw("categorical_bars", "dataset", '{ columns: ["city"] }')],
  },
  grouped_bars: {
    category: "counts",
    title: "Grouped and stacked bars",
    shows: "The number of rows of each category, split by a second column",
    when: "To compare two columns of categories, for example the customers who left, in each plan.",
    read: ["Use `mode: \"percent\"` to compare shares when the bars have very different sizes.", "The first 60 bars are drawn, and the first 30 colors: “Other” holds the rows of the other colors, and the **warnings** of the chart say it."],
    needs: "The first column goes in **columns**, the second in **groupBy**.",
    data: [field("rowName, colName", "string", "The two columns"), field("rows, cols", "string[]", "Their categories drawn"), field("counts", "number[][]", "The number of rows for each pair"), field("otherCounts", "number[]", "For each bar, the rows whose second category has no color of its own"), field("rowCategories, colCategories", "number", "How many categories each column has")],
    names: "Dataset",
    code: [LOAD, draw("grouped_bars", "dataset", '{ columns: ["plan"], groupBy: "churned", options: { mode: "percent" } }')],
  },
  missing_bars: {
    category: "counts",
    title: "Missing values",
    shows: "The number of missing cells in each column",
    when: "Before the preparation, to decide what to fill and what to remove.",
    read: ["A column that is nearly empty rarely helps: [dropColumns](#/docs/preprocessing/featureSelection/dropColumns) removes it.", "For a few gaps, fill them: [imputeSimple](#/docs/preprocessing/missing/imputeSimple)."],
    data: [...BASE, field("columns", "string[]", "The columns"), field("missingCounts", "number[]", "Their missing cells"), field("rowCount", "number", "The rows of the dataset")],
    names: "Dataset",
    code: [LOAD, draw("missing_bars", "dataset")],
  },
  // ── Classification ──
  confusion: {
    category: "classification",
    title: "Confusion matrix",
    shows: "The number of rows of each true class, by predicted class",
    when: "To see which classes the model confuses.",
    read: ["A line is a true class, and a column a predicted class: the right answers are on the diagonal.", "With a rare class, look at its line alone: a good accuracy can hide that it is never found.", '`normalize: "true"` shows the share of each true class that is found (its recall).'],
    data: [SET, field("labels", "string[]", "The classes"), field("counts", "number[][]", "The rows: true class, then predicted class"), field("shown", "number[][]", "What is drawn, after **normalize**"), field("normalize", "string", "The value of the setting")],
    names: "Dataset, LogisticRegression",
    code: [...CLASSIFIER, draw("confusion", "result")],
  },
  roc: {
    category: "classification",
    title: "ROC curve",
    shows: "The positive cases found against the false alarms, for every threshold",
    when: "To compare classifiers without choosing a threshold. With a rare class, prefer the [Precision–recall curve](#/docs/charts/classification/pr).",
    read: ["The closer the curve is to the top left corner, the better.", "The dashed diagonal is a model that answers at random.", "The AUC, in the legend, is 1 for a perfect model and 0.5 at random."],
    needs: "A model that gives probabilities or decision scores. With more than two classes, there is one curve for each class against the others.",
    data: [SET, field("kind", "string", "What is compared with the threshold: `probability` or `decision`"), field("curves", "object[]", "One curve for each class", { children: [field("name", "string", "The class"), field("curve", "object", "Its points, and its area", { children: [field("fpr, tpr", "number[]", "The share of false alarms, and the share of positive cases found"), field("thresholds", "number[]", "The threshold of each point"), field("auc", "number", "The area under the curve")] }), field("prevalence", "number", "The share of the class")] })],
    names: "Dataset, LogisticRegression",
    code: [...CLASSIFIER, draw("roc", "result")],
  },
  pr: {
    category: "classification",
    title: "Precision–recall curve",
    shows: "The precision against the recall, for every threshold",
    when: "When the positive class is rare: frauds, diseases, breakdowns.",
    read: ["Recall: the share of the positive cases that are found. Precision: the share of the alarms that are right.", "The closer the curve is to the top right corner, the better.", "The dashed line is a model that answers at random: the share of the positive class."],
    needs: "A model that gives probabilities or decision scores.",
    data: [SET, field("kind", "string", "What is compared with the threshold: `probability` or `decision`"), field("curves", "object[]", "One curve for each class", { children: [field("name", "string", "The class"), field("curve", "object", "Its points, and its area", { children: PR_CURVE }), field("prevalence", "number", "The share of the class")] })],
    names: "Dataset, LogisticRegression",
    code: [...CLASSIFIER, draw("pr", "result")],
  },
  reliability: {
    category: "classification",
    title: "Calibration",
    shows: "Whether the probabilities are right: 70 % should happen 7 times out of 10",
    when: "When you use the probability itself (a risk, a price), and not only the class.",
    read: ["On the diagonal, the probabilities are right.", "Below it, the model is too sure; above it, not sure enough.", "The bars under the curve give the rows in each group: a point with few rows says little.", "[CalibratedClassifier](#/docs/models/CalibratedClassifier) corrects the probabilities."],
    needs: "A model that gives probabilities.",
    data: [SET, field("strategy", "string", "How the groups are cut"), field("curves", "object[]", "One curve for each class", { children: [field("name", "string", "The class"), field("probPred", "number[]", "The mean probability of each group"), field("probTrue", "number[]", "The share that was really positive"), field("counts", "number[]", "The rows of each group"), field("edges", "number[]", "The limits of the groups")] }), field("edges, hist", "number[]", "The bars under the curve: their limits and their rows")],
    names: "Dataset, LogisticRegression",
    code: [...CLASSIFIER, draw("reliability", "result")],
  },
  threshold: {
    category: "classification",
    title: "Threshold",
    shows: "The precision, the recall and the F1 for every threshold",
    when: "To choose the **threshold** of **predict**, when a missed case and a false alarm do not cost the same.",
    read: ["A lower threshold finds more positive cases, and gives more false alarms.", "Two thresholds are marked: the best F1, and Youden's (the best sum of the two rates of right answers)."],
    needs: "Two classes, and a model that gives probabilities or decision scores.",
    data: [SET, field("positive", "string", "The positive class"), field("curve", "object", "The points of the curves", { children: PR_CURVE }), field("bestF1", "{ threshold: number; f1: number }", "The threshold with the best F1"), field("youden", "number", "Youden's threshold")],
    names: "Dataset, LogisticRegression",
    code: [...CLASSIFIER, draw("threshold", "result")],
  },
  // ── Regression ──
  pred_vs_actual: {
    category: "regression",
    title: "Predicted vs actual",
    shows: "The prediction of each row against its true value",
    when: "The first chart to look at after a regression.",
    read: ["A point on the diagonal is a perfect prediction.", "Points that leave the diagonal at one end: the model is wrong for the largest or smallest values."],
    data: [SET, field("target", "string", "The target"), field("yTrue", "number[]", "The true values"), field("predictions", "number[]", "The predictions"), field("residuals", "number[]", "The true value − the prediction"), field("rowIds", "string[]", "The identifiers of the rows"), field("trend", "null", "Always null here")],
    names: "Dataset, LinearRegression",
    code: [...REGRESSOR, draw("pred_vs_actual", "result")],
  },
  residuals_vs_fitted: {
    category: "regression",
    title: "Residuals",
    shows: "The error of each row against its prediction",
    when: "To see whether a regression misses something.",
    read: ["Good: a flat cloud around 0.", "A curve: the model misses a pattern. Try [polynomialFeatures](#/docs/preprocessing/transform/polynomialFeatures), or a model based on trees.", "A funnel: the errors grow with the value. Try the logarithm of the target."],
    data: [SET, field("target", "string", "The target"), field("yTrue", "number[]", "The true values"), field("predictions", "number[]", "The predictions"), field("residuals", "number[]", "The true value − the prediction"), field("rowIds", "string[]", "The identifiers of the rows"), field("trend", "{ x: number[]; y: number[] } | null", "The curve drawn through the errors")],
    names: "Dataset, LinearRegression",
    code: [...REGRESSOR, draw("residuals_vs_fitted", "result")],
  },
  // ── Understand a model ──
  coefficients: {
    category: "explanation",
    title: "Coefficients",
    shows: "The coefficient of each column of a linear model, with its confidence interval when the model has one",
    when: "To explain a linear or a logistic regression.",
    read: ["To the right of 0, the prediction rises with the column; to the left, it falls.", "An interval that crosses 0: the effect may be none.", "Compare the sizes only when the columns are on the same scale: use [scaleStandard](#/docs/preprocessing/scaling/scaleStandard) first."],
    needs: "`LinearRegression`, `Ridge`, `Lasso` or `LogisticRegression`. The intervals exist for a linear regression, and for a logistic regression with two classes and `penalty: \"none\"`.",
    data: [field("title", "string", "The title"), field("names", "string[]", "The columns"), field("values", "number[]", "Their coefficients"), field("low, high", "number[] | null", "Their confidence intervals"), field("xName", "string", "The name of the axis"), field("note", "string", "What to know")],
    names: "Dataset, LinearRegression",
    code: [...REGRESSOR, draw("coefficients", "result")],
  },
  importances: {
    category: "explanation",
    title: "Feature importances",
    shows: "How much the model uses each column",
    when: "To explain any model, and to find the columns that bring nothing.",
    read: ["A longer bar is a column that matters more.", "The most reliable is the permutation importance: how much the score drops when the column is shuffled. Train with `permutationImportance: true`.", "Two columns that say the same thing share their importance: each looks less useful than it is."],
    needs: "Permutation importances, or a model with importances (forest, gradient boosting) or coefficients (linear models).",
    data: [field("title", "string", "The title"), field("names", "string[]", "The columns, the most important first"), field("values", "number[]", "Their importances"), field("low, high", "number[] | null", "Their spread over the trainings"), field("xName", "string", "The name of the axis"), field("note", "string", "What to know")],
    names: "Dataset, RandomForestClassifier",
    code: [LOAD, "const model = new RandomForestClassifier();", 'const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases", "spending"] }, permutationImportance: true });', draw("importances", "result")],
  },
  pdp_ice: {
    category: "explanation",
    title: "Partial dependence",
    shows: "How the prediction changes when one column changes and the others stay",
    when: "To see in which direction, and in which shape, a column acts in a model that has no coefficients.",
    read: ["The thick line is the average over the rows; each thin line is one row.", "Thin lines that cross: the effect of the column depends on the others.", "Where the column has few rows, the line is a guess."],
    needs: "A training result. The column is one of those before the preparation, and goes in **columns**.",
    data: [field("feature", "string", "The column"), field("categorical", "boolean", "Whether it holds categories"), field("grid", "Array<number | string>", "The values tried"), field("average", "number[]", "The mean prediction for each"), field("ice", "number[][]", "The same, for each row drawn"), field("yName", "string", "What is predicted"), field("centered", "boolean", "Whether the lines start at 0"), field("nRows", "number", "The rows used")],
    names: "Dataset, RandomForestClassifier",
    code: [LOAD, "const model = new RandomForestClassifier();", 'const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases", "spending"] } });', draw("pdp_ice", "result", '{ columns: ["visits"] }')],
  },
  // ── Training ──
  metric_bars: {
    category: "training",
    title: "Metrics",
    shows: "Each metric, on the training rows and on the test rows",
    when: "To see all the scores at once, and whether the model learned its rows by heart.",
    read: ["Close bars: the model works as well on new rows.", "Much better on the training rows: it learned them by heart. Try a simpler model, or more rows."],
    data: [...BASE, field("metrics", "object[]", "Each bar", { children: [field("name", "string", "The metric"), field("value", "number | null", "Its value"), field("direction", "string", "`higher_better`, `lower_better` or `none`"), field("series", "string", "The part: `train` or `test`")] }), field("nSplits", "number", "The number of splits: each value is the mean over them"), field("modelLabel", "string", "The model")],
    names: "Dataset, LogisticRegression",
    code: [...CLASSIFIER, draw("metric_bars", "result")],
  },
  loss_curve: {
    category: "training",
    title: "Training loss",
    shows: "The loss of a neural network at each epoch",
    when: "To see whether the training of an `MLP` went well, and lasted long enough.",
    read: ["It falls, then becomes flat: the training is finished.", "It still falls at the end: give more **epochs**.", "It jumps: lower the **learningRate**."],
    needs: "An `MLP`.",
    data: [field("loss", "number[]", "The loss of each epoch"), field("stopped", "number | null", "The epoch where the early stopping stopped")],
    names: "Dataset, MLP",
    code: [LOAD, "const model = new MLP({ epochs: 60 });", 'const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });', draw("loss_curve", "result")],
  },
  learning_curve: {
    category: "training",
    title: "Learning curve",
    shows: "The score with more and more training rows",
    when: "To know whether more data would help.",
    read: ["The two curves meet: more rows will help little. Try better columns, or another model.", "They stay apart, and the lower one still rises: more rows will help."],
    needs: "A training result. The model is trained several times, so it can take a while.",
    data: [field("metric", "string", "The metric"), field("lines", "object[]", "Each size tried", { children: [field("x", "number", "The training rows"), field("train, test", "{ mean: number; std: number; n: number }", "The score on the training rows and on the others: its mean and spread over **n** trainings")] }), field("xName, title", "string", "The texts of the chart"), field("logX", "boolean", "Whether the axis is logarithmic")],
    names: "Dataset, RandomForestClassifier",
    code: [LOAD, "const model = new RandomForestClassifier({ maxDepth: 5 });", 'const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] }, protocol: { kind: "stratified_kfold" } });', draw("learning_curve", "result")],
  },
  // ── Clusters and anomalies ──
  cluster_scatter: {
    category: "groups",
    title: "Clusters",
    shows: "The rows on two columns, colored by cluster",
    when: "To see what the groups of a `KMeans` are.",
    read: ["Groups that are well apart are easy to describe.", "Groups that overlap here can be apart on the other columns: try several pairs."],
    needs: "A `KMeans`, and two columns of the data in **columns**.",
    data: [field("xName, yName", "string", "The two columns"), field("clusters", "string[]", "The clusters"), field("points", "Array<[number, number, number]>", "Each row: its two values, and its cluster"), field("rowIds", "string[]", "The identifiers of the rows")],
    names: "Dataset, KMeans",
    code: [...CLUSTERS, draw("cluster_scatter", "result", '{ columns: ["visits", "purchases"] }')],
  },
  silhouette: {
    category: "groups",
    title: "Silhouette",
    shows: "How well each row fits in its cluster",
    when: "To judge a clustering, and to compare several numbers of clusters.",
    read: ["Near 1, the row is well inside its cluster. Near 0, it is between two. Below 0, it is closer to another one.", "The dashed line is the mean: the higher, the better.", "Good: clusters of similar widths that all pass the dashed line."],
    needs: "The training result of a `KMeans`.",
    data: [field("clusters", "Array<{ name: string; values: number[] }>", "The silhouettes of each cluster, in order"), field("mean", "number", "Their mean"), field("n", "number", "The number of rows")],
    names: "Dataset, KMeans",
    code: [...CLUSTERS, draw("silhouette", "result")],
  },
  elbow: {
    category: "groups",
    title: "Elbow",
    shows: "The quality of a clustering for each number of clusters",
    when: "To choose **nClusters** of a `KMeans`.",
    read: ["The inertia always goes down. Look for the bend: after it, another cluster brings little.", "The silhouette, on the second axis, is best at its highest point."],
    needs: "The training result of a `KMeans`. The model is trained once for each number, so it can take a while.",
    data: [field("algorithm", "string", "The model"), field("ks", "number[]", "The numbers of clusters tried"), field("series", "Array<{ name: string; values: number[]; axis: number }>", "The inertia and the mean silhouette"), field("current", "number", "The number of clusters of your model")],
    names: "Dataset, KMeans",
    code: [...CLUSTERS, draw("elbow", "result")],
  },
  anomaly_scores: {
    category: "groups",
    title: "Anomaly scores",
    shows: "How many rows have each anomaly score, and the limit above which a row is unusual",
    when: "To choose **contamination** of an `IsolationForest`.",
    read: ["The further to the right, the more unusual the row.", "The rows beyond the vertical line are the anomalies.", "A small group far to the right is a clear sign; a long smooth tail means that the limit is a choice."],
    needs: "An `IsolationForest`.",
    data: [field("title, xName", "string", "The texts of the chart"), field("edges", "number[]", "The limits of the bars"), field("counts", "number[][]", "The rows in each bar"), field("names", "string[]", "The name of each series"), field("marks", "Array<{ x: number; label: string }>", "The limit of the model")],
    names: "Dataset, IsolationForest",
    code: [LOAD, "const model = new IsolationForest({ contamination: 0.05 });", 'const result = await model.train(null, dataset, { features: { include: ["age", "visits", "purchases", "spending"] } });', draw("anomaly_scores", "result")],
  },
};
