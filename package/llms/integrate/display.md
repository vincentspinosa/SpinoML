# Display results and charts

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Display results and charts

SpinoML gives values, and your interface shows them the way it wants. There are three levels: ready-made pages and images, charts drawn in your page, and plain values.

### A ready-made report

`result.toHtml()` gives a complete page: metrics, charts, settings. Send it as it is, or show it in a frame. `result.toMarkdown()` gives the same as text.

```ts
import http from "node:http";
import { Dataset, LogisticRegression } from "spinoml";

const result = await new LogisticRegression().train("diagnosis", await Dataset.tutorial(), { features: { exclude: ["id"] } });
const page = await result.toHtml();
http.createServer((_request, response) => response.writeHead(200, { "content-type": "text/html; charset=utf-8" }).end(page)).listen(3000);
```

### Charts as images

`chart.toSvg()` gives an SVG text, sharp at any size, with nothing more to install. `chart.toBuffer("png")` gives an image for an email or a document.

```ts
import { Chart, Dataset } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
const svg = chart.toSvg({ widthMm: 160, heightMm: 100 });
console.log(`<figure>${svg}</figure>`);
```

### Charts drawn in the page

For a chart that reacts to the mouse, send `chart.toJSON()` to the page, and draw its `option` with [Apache ECharts](https://echarts.apache.org) (`npm install echarts`):

```js
import * as echarts from "echarts";

const { option } = await (await fetch("/api/charts/income")).json();
echarts.init(document.getElementById("chart")).setOption(option);
```

The chart is laid out for 640 × 420 pixels. For another size, give the one of your element: `chart.toJSON({ width: 900, height: 500 })`.

The option is plain JSON. Change it before drawing it, for example its colors: `{ ...option, color: ["teal", "orange"] }`.

To use another chart library, take `chart.toJSON().data`: the values themselves, such as the points of a ROC curve or the counts of a histogram. They are computed and [tested](llms/accuracy.md) by SpinoML, whatever draws them.

`listChartKinds()` lists the charts, what each is drawn from and its options: enough to offer a choice in your interface.

### Metrics

```ts
import { Dataset, LogisticRegression, listMetrics } from "spinoml";

const result = await new LogisticRegression().train("diagnosis", await Dataset.tutorial(), { features: { exclude: ["id"] } });
const metrics = listMetrics("binary").flatMap((metric) => {
  const value = result.summary.test?.[metric.metricId];
  return value ? [{ label: metric.label, value: value.mean, better: metric.direction, help: metric.formula }] : [];
});
console.table(metrics);
```

`listMetrics` gives each metric's name, formula and better direction, so a page can explain what it shows.

### Tables

- `dataset.rows({ start: 0, stop: 50 })` gives a page of rows, and `dataset.nRows` their number.
- `dataset.columns` gives the names, types and missing values of the columns, and `dataset.profile` their statistics.
- `await output.toDataset()` and `await result.toDataset()` give the rows with their predictions.
- `output.toCsvText()` gives a file to download.

### The rule for JSON

**toJSON** gives plain JSON with a **formatVersion**. `NaN` and infinite numbers become `null`, because JSON has no such numbers: a metric that cannot be computed is `null`, not 0. The TypeScript types of these objects are exported: `TrainingResultJson`, `ModelOutputJson`, `ChartJson`.
