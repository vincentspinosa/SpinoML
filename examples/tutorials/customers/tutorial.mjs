// #region load
import { Dataset } from "spinoml";

const [customers] = await Dataset.loadZip("wholesale.zip");
const products = [
  "Fresh",
  "Milk",
  "Grocery",
  "Frozen",
  "Detergents_Paper",
  "Delicassen",
];
console.log(customers.nRows, "customers");
const { summary } = customers.profile;
console.table(
  summary.filter((column) => products.includes(column.column)),
  ["column", "min", "median", "mean", "max"],
);
// #endregion

// #region first
import { DataScript, IsolationForest } from "spinoml";

const forest = new IsolationForest({ contamination: 0.05, seed: 42 });
const spending = () =>
  new DataScript("Spending").add("keep_columns", { columns: products });

async function mostUnusual(result, count) {
  const scored = await result.toDataset();
  return scored
    .rows()
    .sort((a, b) => b.anomaly_score - a.anomaly_score)
    .slice(0, count)
    .map(({ Channel, Region, prediction_set, anomaly, ...row }) => ({
      ...row,
      anomaly_score: row.anomaly_score.toFixed(2),
    }));
}

const first = await forest.train(null, customers, { script: spending() });
console.table(await mostUnusual(first, 5));
// #endregion

// #region log
const script = spending().add("log", { columns: products });
const result = await forest.train(null, customers, { script });
console.table(await mostUnusual(result, 5));
// #endregion

// #region chart
import { Chart } from "spinoml";

const chart = await Chart.create(
  "anomaly_scores",
  { result },
  { title: "Anomaly score of the 440 customers" },
);
await chart.save("scores.svg", { widthMm: 150, heightMm: 95 });
// #endregion

// #region why
const typical = Object.fromEntries(
  summary.map((column) => [column.column, column.median]),
);
const [strangest] = await mostUnusual(result, 1);
for (const product of products) {
  const ratio = strangest[product] / typical[product];
  console.log(product.padEnd(16), strangest[product], `= ${ratio.toFixed(2)} x`);
}
// #endregion

// #region new
await result.model.save("unusual-customers.json");

const newCustomers = [
  {
    Fresh: 9200,
    Milk: 3100,
    Grocery: 4800,
    Frozen: 1900,
    Detergents_Paper: 700,
    Delicassen: 1100,
  },
  {
    Fresh: 12,
    Milk: 38000,
    Grocery: 150,
    Frozen: 9000,
    Detergents_Paper: 21000,
    Delicassen: 5,
  },
];
const output = await result.model.predict(newCustomers);
const limit = -result.introspection.offset;
output.predictions.forEach((prediction, i) => {
  const score = output.scores[i].toFixed(2);
  console.log(score, prediction === -1 ? "to check" : "usual");
});
console.log("Limit:", limit.toFixed(2));
// #endregion
