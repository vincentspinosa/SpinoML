// A server component: it computes the chart, the browser draws it.
import { Chart } from "spinoml";
import { ChartView } from "./chart-view.jsx";
import { trainedModel } from "./model.js";

export const dynamic = "force-dynamic";

export default async function Page() {
  const result = await trainedModel();
  const chart = await Chart.create("roc", { result });
  return (
    <main>
      <h1>Accuracy on the test rows: {(100 * result.summary.test.accuracy.mean).toFixed(1)}%</h1>
      <ChartView option={chart.toJSON().option} />
    </main>
  );
}
