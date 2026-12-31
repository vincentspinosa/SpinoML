// The linear regression of step 4, for compare.py: its predictions and the rows of each part.
import { writeFile } from "node:fs/promises";
import { DataScript, Dataset, LinearRegression } from "spinoml";
import { splitTrainValTest } from "spinoml/preprocessing";

const houses = await Dataset.load("housing.csv");
const dataset = await Dataset.fromRows(houses.rows().map((house, row) => ({ ...house, row })), { target: "median_house_value" });
const { train, validation, test } = await splitTrainValTest(dataset, { validation: 0.2, test: 0.2, seed: 42 });
const script = new DataScript("Prepare the districts")
  .add("impute_simple", { columns: ["total_bedrooms"], strategy: "median" })
  .add("expression", { name: "rooms_per_household", formula: "[total_rooms] / [households]" })
  .add("expression", { name: "people_per_household", formula: "[population] / [households]" })
  .add("one_hot", { columns: ["ocean_proximity"] })
  .add("drop_columns", { columns: ["row"] });
const { model, summary } = await new LinearRegression().train("median_house_value", train, { script, validationData: validation });
const { predictions } = await model.predict(test);
const rows = (part) => part.rows().map((r) => r.row);
await writeFile("compare.json", JSON.stringify({ train: rows(train), test: rows(test), predictions, mae: summary.test.mae.mean, validation: rows(validation) }));
