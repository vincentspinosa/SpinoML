# Charts

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Chart

**create** computes its values with the engine (from a dataset, a training result or prediction outputs) and builds the ECharts option; **save** writes it as SVG, PNG, PDF, CSV, JSON or a standalone HTML page, in a style made for publications. A saved SVG, PNG, PDF or JSON file holds the chart document, so **load** draws it again, on the same data or on others.

Every chart has its page, with a picture and its settings: they are listed in spinoml/charts (in this file). `listChartKinds()` gives the same in code.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const histogramChart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
await histogramChart.save("income_histogram.svg");
```

## Chart › Instantiate

A Chart has no public constructor: use `Chart.create` (a new chart) or `Chart.load` (a chart file SpinoML wrote). Every instance has the properties and methods below.

Properties and methods:
- **kind** (`string`): Which chart, for example `histogram`.
- **label** (`string`): Its name, to show.
- **data** (`unknown`): The values drawn: the page of each chart gives their fields.
- **option** (`EChartsOption`): The ECharts option (plain JSON): draw it with your own ECharts if you like.
- **document** (`ChartDocument`): What the chart is, to draw it again: its columns, its settings, its size.
  - **format** (`"spinoml-chart"`): The kind of file.
    - `"spinoml-chart"`: The only value.
  - **version** (`number`): The version of the format.
  - **kind** (`string`): The chart.
  - **columns** (`string[]`): The columns drawn.
  - **groupBy** (`string | null`): The column of the groups.
  - **options** (`Record<string, unknown>`): Its settings.
  - **title** (`string | null | undefined`): Its title, when you gave one.
  - **annotations** (`object[] | undefined`): Lines, bands and texts added to the chart. `Chart.create` makes none.
    - **type** (`string`): What it is.
      - `"hline"`: A horizontal line, at **y**.
      - `"vline"`: A vertical line, at **x**.
      - `"band"`: A band between **from** and **to**, on **axis**.
      - `"text"`: A **text** at **x** and **y**.
      - `"caption"`: A **text** under the chart.
    - **x** (`number | string`): Its place on the horizontal axis.
    - **y** (`number`): Its place on the vertical axis.
    - **axis** (`"x" | "y"`): The axis of a band.
      - `"x"`: The horizontal one.
      - `"y"`: The vertical one.
    - **from, to** (`number`): The limits of a band.
    - **label** (`string | undefined`): The text of a line or a band.
    - **text** (`string`): The text.
  - **export** (`object | null | undefined`): Its size.
    - **format** (`"svg" | "png"`): The image it was made for.
      - `"svg"`: SVG.
      - `"png"`: PNG.
    - **widthMm, heightMm** (`number`): In millimetres.
    - **fontSize** (`number`): In points.
    - **scale** (`number`): Pixels of the PNG for one CSS pixel.
  - **source** (`object | null | undefined`): What it was drawn from.
    - **spinomlVersion** (`string`): The version of the package.
    - **datasetFingerprint** (`string | null | undefined`): The fingerprint of the data.
    - **runAlgorithm** (`string | null | undefined`): The algorithm.
    - **runSeed** (`string | null | undefined`): The seed of the training.
- **warnings** (`string[]`): Messages to read (rows dropped, values out of range…).
- `static create(kind, ctx, request?): Promise<Chart>`: Draw a chart.
- `static load(file, ctx): Promise<Chart>`: Draw a saved chart again.
- `toSvg(settings?: ExportSettings): string`: The SVG.
- `save(file: string, settings?: ExportSettings): Promise<string>`: Write the chart.
- `toBuffer(format: ChartFormat, settings?: ExportSettings): Promise<Uint8Array>`: The chart as the bytes of a file.
- `toJSON(size?: { width?: number; height?: number }): ChartJson`: The values and the ECharts option, to draw it in a page.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const scatterChart = await Chart.create("scatter_trend", { dataset }, { columns: ["age", "income"], options: { colorBy: "churned" } });
console.log(scatterChart.kind, scatterChart.warnings);
```

## Chart › create

Computes the chart from one source given in **ctx**. A chart that needs another source throws `UnsupportedOperationError`; columns of the wrong number or type throw `OptionError`.

Signature:
```ts
static create(kind: string, ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

Parameters:
- **kind** (`string`; required): Which chart.
  - `"histogram"`: [Histogram](llms/charts/distributions.md): how many rows fall in each range of values of a column.
  - `"missing_bars"`: [Missing values](llms/charts/counts.md): the number of missing cells in each column.
  - `"categorical_bars"`: [Category counts](llms/charts/counts.md): the number of rows of each category of a column, the most frequent first.
  - `"hexbin"`: [Hexagonal bins](llms/charts/relations.md): the number of rows in each small area, for two columns.
  - `"metric_bars"`: [Metrics](llms/charts/training.md): each metric, on the training rows and on the test rows.
  - `"correlation_heatmap"`: [Correlation matrix](llms/charts/relations.md): the correlation of every pair of numeric columns.
  - `"line"`: [Line](llms/charts/relations.md): the values of one column or more, in the order of the rows or along another column.
  - `"box_grouped"`: [Box plots](llms/charts/distributions.md): the median, the quartiles and the far values of a column, for each group.
  - `"scatter_trend"`: [Scatter plot](llms/charts/relations.md): one point for each row, placed by two columns; a color, a size and a trend line can be added.
  - `"grouped_bars"`: [Grouped and stacked bars](llms/charts/counts.md): the number of rows of each category, split by a second column.
  - `"pred_vs_actual"`: [Predicted vs actual](llms/charts/regression.md): the prediction of each row against its true value.
  - `"residuals_vs_fitted"`: [Residuals](llms/charts/regression.md): the error of each row against its prediction.
  - `"coefficients"`: [Coefficients](llms/charts/explanation.md): the coefficient of each column of a linear model, with its confidence interval when the model has one.
  - `"importances"`: [Feature importances](llms/charts/explanation.md): how much the model uses each column.
  - `"confusion"`: [Confusion matrix](llms/charts/classification.md): the number of rows of each true class, by predicted class.
  - `"roc"`: [ROC curve](llms/charts/classification.md): the positive cases found against the false alarms, for every threshold.
  - `"pr"`: [Precision–recall curve](llms/charts/classification.md): the precision against the recall, for every threshold.
  - `"reliability"`: [Calibration](llms/charts/classification.md): whether the probabilities are right: 70 % should happen 7 times out of 10.
  - `"threshold"`: [Threshold](llms/charts/classification.md): the precision, the recall and the F1 for every threshold.
  - `"loss_curve"`: [Training loss](llms/charts/training.md): the loss of a neural network at each epoch.
  - `"cluster_scatter"`: [Clusters](llms/charts/groups.md): the rows on two columns, colored by cluster.
  - `"silhouette"`: [Silhouette](llms/charts/groups.md): how well each row fits in its cluster.
  - `"anomaly_scores"`: [Anomaly scores](llms/charts/groups.md): how many rows have each anomaly score, and the limit above which a row is unusual.
  - `"learning_curve"`: [Learning curve](llms/charts/training.md): the score with more and more training rows.
  - `"pdp_ice"`: [Partial dependence](llms/charts/explanation.md): how the prediction changes when one column changes and the others stay.
  - `"elbow"`: [Elbow](llms/charts/groups.md): the quality of a clustering for each number of clusters.
- **ctx** (`ChartContextInput`; required): What the chart is drawn from: the data, a training or a prediction. Give one of **dataset**, **result**, **output**, **outputsFile** and **predictionRun**. A **dataset** can go with any of the others: the same rows, for the chart `cluster_scatter`, or other rows as they were before any preparation, for `pdp_ice`.
  - **dataset** (`Dataset`; optional): A dataset, for the charts of the data.
  - **result** (`TrainingResult`; optional): The result of a training, for the charts of a model.
  - **output** (`ModelOutput`; optional): A prediction, for the charts of a model on these rows. What **predict** or `predictMany` gives. The rows must hold the true values for the charts that compare them.
  - **outputsFile** (`string | object`; optional): The file that **saveOutputs** wrote: its path, its object or its bytes.
  - **model** (`TrainedModel`; optional): With **outputsFile**: the model, for the charts that read it (coefficients, importances…).
  - **predictionRun** (`string | PredictionRun`; optional): The predictions of several models: a `PredictionRun`, or the path of its file.
  - **modelLabel** (`string`; optional, default the first model of the run): With **predictionRun**: which model, by its name in the run.
- **request** (`ChartRequestInput`; optional, default `{}`): The columns, the groups, the settings and the title.
  - **columns** (`ReadonlyArray<string | number>`; optional): The columns to draw: names, or numbers from 0. The page of each chart says how many it takes.
  - **groupBy** (`string | null`; optional, default `null`): A column that makes groups. Only for [Box plots](llms/charts/distributions.md) and [Grouped and stacked bars](llms/charts/counts.md): refused by the others.
  - **options** (`Record<string, unknown>`; optional, default `{}`): The settings of the chart, by name. They are on the page of each chart.
  - **title** (`string | null`; optional, default the chart's own title): Another title.
  - **signal** (`AbortSignal`; optional): Stops the work when it is aborted: **create** then throws `CancelledError`.

Returns:
- **result** (`Promise<Chart>`): The chart.

Example:
```ts
import { Chart } from "spinoml/charts";
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const rocChart = await Chart.create("roc", { result });
await rocChart.save("roc_curve.png", { dpi: 300 });
```

## Chart › load

Reads the chart document in a `.json` file, or embedded in an `.svg`, `.png` or `.pdf` file SpinoML wrote, and draws it again on the source in **ctx**.

Signature:
```ts
static load(file: string, ctx: ChartContextInput): Promise<Chart>;
```

Parameters:
- **file** (`string`; required): The chart file's path.
- **ctx** (`ChartContextInput`; required): What the chart is drawn from.
  - (Its fields: above, under Chart › create › ctx.)

Returns:
- **result** (`Promise<Chart>`): The chart.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers_2027.csv");
const histogramChart = await Chart.load("income_histogram.svg", { dataset });
await histogramChart.save("income_histogram_2027.svg");
```

## Chart › toSvg

Renders the chart with ECharts' server-side renderer (publication style), with the chart document embedded. No optional package is needed.

Signature:
```ts
toSvg(settings?: ExportSettings): string;
```

Parameters:
- **settings** (`ExportSettings`; optional, default `{}`): The size and font.
  - **widthMm** (`number`; optional, default the chart's own): The width in millimetres. Common widths of a column in a journal: 85, 114 or 174.
  - **heightMm** (`number`; optional, default the chart's own): The height in millimetres.
  - **fontSize** (`number`; optional, default the chart's own): The size of the text in points.
  - **scale** (`number`; optional, default `4`): PNG and PDF: how many pixels for one CSS pixel. More is sharper, and heavier.
  - **dpi** (`number`; optional): PNG and PDF: the same choice in dots per inch, instead of **scale**. 300 is usual for print.

Returns:
- **result** (`string`): The SVG.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const boxPlotChart = await Chart.create("box_grouped", { dataset }, { columns: ["income"] });
const svgText = boxPlotChart.toSvg({ widthMm: 120, heightMm: 80 });
console.log(svgText.length);
```

## Chart › save

Writes the chart; the format comes from the extension: `.svg`, `.png`, `.pdf`, `.csv` (the values), `.json` (the description of the chart) or `.html` (a page of its own). PNG needs the optional package `@resvg/resvg-js`, PDF needs it and `jpeg-js`: without them, `OptionalDependencyError` says what to install.

Signature:
```ts
save(file: string, settings?: ExportSettings): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write; its extension is the format.
- **settings** (`ExportSettings`; optional, default `{}`): The size, font and resolution.
  - (Its fields: above, under Chart › toSvg › settings.)

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const correlationChart = await Chart.create("correlation_heatmap", { dataset });
await correlationChart.save("correlations.pdf", { widthMm: 160, heightMm: 120, fontSize: 9 });
```

## Chart › toBuffer

Gives the bytes **save** writes, to answer a request or store the image without a file. PNG and PDF need the same optional packages as **save**.

Signature:
```ts
toBuffer(format: ChartFormat, settings?: ExportSettings): Promise<Uint8Array>;
```

Parameters:
- **format** (`ChartFormat`; required): The format of the file.
  - `"svg"`: An image, sharp at any size. `Chart.load` can draw the chart again from it.
  - `"png"`: An image in pixels. Needs `@resvg/resvg-js`.
  - `"pdf"`: A document. Needs `@resvg/resvg-js` and `jpeg-js`.
  - `"csv"`: The values drawn, as a table.
  - `"json"`: The description of the chart, for `Chart.load`.
  - `"html"`: A page of its own, that works without a network.
- **settings** (`ExportSettings`; optional, default `{}`): The size, font and resolution.
  - (Its fields: above, under Chart › toSvg › settings.)

Returns:
- **result** (`Promise<Uint8Array>`): The file's bytes.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const histogramChart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
const imageBytes = await histogramChart.toBuffer("png", { dpi: 150 });
console.log(imageBytes.length);
```

## Chart › toJSON

Gives the chart as plain JSON. In the page, ECharts draws it: `echarts.init(element).setOption(chart.option)`. See [Display results and charts](llms/integrate/display.md).

Signature:
```ts
toJSON(size?: { width?: number; height?: number }): ChartJson;
```

Parameters:
- **size** (`{ width?: number; height?: number }`; optional, default `{ width: 640, height: 420 }`): The size of the element of the page, in pixels: names, legend and shapes are placed for it.
  - **width** (`number`; optional, default `640`): Its width.
  - **height** (`number`; optional, default `420`): Its height.

Returns:
- **result** (`ChartJson`): The chart.
  - **formatVersion** (`string`): The version of this description.
  - **kind** (`string`): The chart.
  - **label** (`string`): Its name, to show.
  - **data** (`unknown`): The values drawn: the page of each chart gives their fields.
  - **option** (`Record<string, unknown>`): The ECharts option, to draw it in a page.
  - **warnings** (`string[]`): Messages to read.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const histogramChart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
const responseBody = JSON.stringify(histogramChart.toJSON());
console.log(responseBody.length);
```

## listChartKinds

Lists the charts with what each is drawn from, the columns it takes and its settings.

Signature:
```ts
function listChartKinds(purpose?: "data" | "model"): ChartKindInfo[];
```

Parameters:
- **purpose** (`"data" | "model"`; optional): Only the charts of the data, or only those of a model. Without it: both.
  - `"data"`: The charts of the data.
  - `"model"`: The charts of a model.

Returns:
- **result** (`ChartKindInfo[]`): One entry for each chart.
  - **kind** (`string`): The name to give to `Chart.create`.
    - (Its values: above, under Chart › create › kind.)
  - **label** (`string`): Its name, to show.
  - **purpose** (`"data" | "model"`): What it is about.
    - `"data"`: The data.
    - `"model"`: A model.
  - **doc** (`string`): What it shows.
  - **sources** (`Array<"dataset" | "result" | "outputs">`): What it can be drawn from.
    - `"dataset"`: A dataset.
    - `"result"`: The result of a training.
    - `"outputs"`: A prediction, or a file of predictions.
  - **columns** (`object | null`): The columns it takes; null: none.
    - **min, max** (`number`): How many.
    - **numeric** (`boolean`): true: columns of numbers only.
  - **groupBy** (`boolean`): Whether it takes a column that makes groups.
  - **needsTruth** (`boolean`): Whether it compares the predictions with the true values: the rows predicted must then hold them.
  - **needsFittedModel** (`boolean`): Whether it also needs the model when it is drawn from a file of predictions.
  - **refits** (`boolean`): Whether it trains the model again, which takes time.
  - **options** (`object[]`): Its settings.
    - **name** (`string`): The name.
    - **type** (`string`): What it takes.
    - **default** (`unknown`): Its value when you leave it out.
    - **choices** (`unknown[] | null`): The accepted values; null when it is not a choice.
    - **help** (`string | null`): What it does.

Example:
```ts
import { listChartKinds } from "spinoml/charts";

const modelChartKinds = listChartKinds("model");
console.log(modelChartKinds.map((chartKind) => `${chartKind.kind}: ${chartKind.label}`));
```

## Every chart

- Distributions (llms/charts/distributions.md): `histogram`: how many rows fall in each range of values of a column; `box_grouped`: the median, the quartiles and the far values of a column, for each group
- Relations and trends (llms/charts/relations.md): `scatter_trend`: one point for each row, placed by two columns; a color, a size and a trend line can be added; `hexbin`: the number of rows in each small area, for two columns; `correlation_heatmap`: the correlation of every pair of numeric columns; `line`: the values of one column or more, in the order of the rows or along another column
- Counts (llms/charts/counts.md): `categorical_bars`: the number of rows of each category of a column, the most frequent first; `grouped_bars`: the number of rows of each category, split by a second column; `missing_bars`: the number of missing cells in each column
- Classification (llms/charts/classification.md): `confusion`: the number of rows of each true class, by predicted class; `roc`: the positive cases found against the false alarms, for every threshold; `pr`: the precision against the recall, for every threshold; `reliability`: whether the probabilities are right: 70 % should happen 7 times out of 10; `threshold`: the precision, the recall and the F1 for every threshold
- Regression (llms/charts/regression.md): `pred_vs_actual`: the prediction of each row against its true value; `residuals_vs_fitted`: the error of each row against its prediction
- Understand a model (llms/charts/explanation.md): `coefficients`: the coefficient of each column of a linear model, with its confidence interval when the model has one; `importances`: how much the model uses each column; `pdp_ice`: how the prediction changes when one column changes and the others stay
- Training and evaluation (llms/charts/training.md): `metric_bars`: each metric, on the training rows and on the test rows; `loss_curve`: the loss of a neural network at each epoch; `learning_curve`: the score with more and more training rows
- Clusters and anomalies (llms/charts/groups.md): `cluster_scatter`: the rows on two columns, colored by cluster; `silhouette`: how well each row fits in its cluster; `elbow`: the quality of a clustering for each number of clusters; `anomaly_scores`: how many rows have each anomaly score, and the limit above which a row is unusual
