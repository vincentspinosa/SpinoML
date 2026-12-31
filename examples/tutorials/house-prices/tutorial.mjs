// #region load
import { Dataset } from "spinoml";

const dataset = await Dataset.load("housing.csv", { target: "median_house_value" });
console.log(dataset.nRows, "rows");
console.table(dataset.columns);
// #endregion

// #region split
import { splitTrainValTest } from "spinoml/preprocessing";

const { train, validation, test } = await splitTrainValTest(dataset, {
  validation: 0.2,
  test: 0.2,
  seed: 42,
});
console.log(train.nRows, validation.nRows, test.nRows);
// #endregion

// #region prepare
import { DataScript } from "spinoml";

const script = new DataScript("Prepare the districts")
  .add("impute_simple", { columns: ["total_bedrooms"], strategy: "median" })
  .add("expression", {
    name: "rooms_per_household",
    formula: "[total_rooms] / [households]",
  })
  .add("expression", {
    name: "people_per_household",
    formula: "[population] / [households]",
  })
  .add("one_hot", { columns: ["ocean_proximity"] });
console.log(script.validate(train).ok);
// #endregion

// #region linear
import { LinearRegression } from "spinoml";

const target = "median_house_value";
const options = { script, validationData: validation, seed: 42 };
const dollars = (metric) => `$${Math.round(metric.mean).toLocaleString("en-US")}`;

const linear = await new LinearRegression().train(target, train, options);
console.log("Always the mean:  ", dollars(linear.baselineSummary.test.mae));
console.log("Linear regression:", dollars(linear.summary.test.mae));
// #endregion

// #region boosting
import { GradientBoostingRegressor } from "spinoml";

const small = await new GradientBoostingRegressor().train(target, train, options);
console.log("100 trees, depth 3:", dollars(small.summary.test.mae));

const large = await new GradientBoostingRegressor({
  nEstimators: 300,
  maxDepth: 5,
}).train(target, train, options);
console.log("300 trees, depth 5:", dollars(large.summary.test.mae));
// #endregion

// #region importances
import { Chart } from "spinoml";

const importances = await Chart.create("importances", { result: large });
await importances.save("importances.svg", { widthMm: 150, heightMm: 95 });
// #endregion

// #region test
const output = await large.model.predict(test);
const { mae, r2 } = output.metrics.values;
console.log("Average error:", Math.round(mae.value), "dollars");
console.log("R²:", r2.value.toFixed(3));

const predictedVsActual = await Chart.create(
  "pred_vs_actual",
  { output },
  { title: "Predicted and actual prices, test part" },
);
await predictedVsActual.save("predicted-vs-actual.svg", {
  widthMm: 150,
  heightMm: 95,
});
// #endregion

// #region use
import { Model } from "spinoml";

await large.model.save("house-prices.json");

const model = await Model.load("house-prices.json");
const { predictions } = await model.predict({
  longitude: -122.25,
  latitude: 37.85,
  housing_median_age: 41,
  total_rooms: 1800,
  total_bedrooms: null,
  population: 800,
  households: 330,
  median_income: 5.2,
  ocean_proximity: "NEAR BAY",
});
console.log("Predicted price:", Math.round(predictions[0]), "dollars");
// #endregion
