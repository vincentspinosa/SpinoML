import { Chart } from "spinoml";
import { ChartView } from "./chart.jsx";
import { PersonForm } from "./form.jsx";
import { getModel } from "./model.js";

export const dynamic = "force-dynamic";

export default async function Page() {
  const model = await getModel();
  const { columns } = await model.inputSchema();
  const chart = await Chart.create("threshold", {
    outputsFile: "income-outputs.json",
  });
  return (
    <main>
      <h1>Is this income above 50K?</h1>
      <PersonForm columns={columns} />
      <h2>How precise is the model?</h2>
      <ChartView option={chart.toJSON().option} />
    </main>
  );
}
