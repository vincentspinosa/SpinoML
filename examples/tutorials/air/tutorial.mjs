// #region load
import { Dataset } from "spinoml";

const [air] = await Dataset.loadZip("beijing.zip", { target: "pm2.5" });
console.log(air.nRows, "hours,", air.profile.missingByColumn["pm2.5"], "missing");
console.table(air.rows([24, 25, 26]));
// #endregion

// #region features
import { DataScript } from "spinoml";

const HOURS = 12;
const wind = ["cbwd_NE", "cbwd_NW", "cbwd_SE", "cbwd_cv"];
const now = ["DEWP", "TEMP", "PRES", "Iws", ...wind];

const script = new DataScript("Only what was known 12 hours before")
  .add("one_hot", { columns: ["cbwd"] })
  .add("lag", { columns: ["pm2.5", ...now], periods: HOURS })
  .add("rolling", {
    columns: [`pm2.5_lag${HOURS}`],
    window: 24,
    stat: "mean",
    minPeriods: 12,
  })
  .add("diff", { columns: [`PRES_lag${HOURS}`], periods: 12 })
  .add("drop_columns", { columns: [...now, "Is", "Ir"] });

const built = await script.run(air);
const lagged = built.columns.map((c) => c.name).filter((n) => n.includes("_lag"));
console.log(lagged.join(", "));
// #endregion

// #region complete
import { dropRowsMissing, splitTemporal } from "spinoml/preprocessing";

const complete = await dropRowsMissing(built, {
  columns: ["pm2.5", ...lagged],
  how: "any",
});
const { train, validation, test } = await splitTemporal(complete, {
  timeColumn: "No",
  validation: 0.2,
  test: 0.2,
});
for (const [name, part] of Object.entries({ train, validation, test })) {
  const [first, last] = part.rows([0, -1]);
  const days = [first, last].map((r) => `${r.year}-${r.month}-${r.day}`);
  console.log(name.padEnd(10), part.nRows, "hours,", days.join(" to "));
}
// #endregion

// #region naive
function naiveError(part) {
  const errors = part
    .rows()
    .map((r) => Math.abs(r["pm2.5"] - r[`pm2.5_lag${HOURS}`]));
  return errors.reduce((sum, e) => sum + e, 0) / errors.length;
}
console.log("Same as now:", naiveError(validation).toFixed(1));
// #endregion

// #region models
import { GradientBoostingRegressor, LinearRegression } from "spinoml";

const features = { exclude: ["No", "year", "day"] };
const options = { features, validationData: validation };

const linear = await new LinearRegression().train("pm2.5", train, options);
console.log("Linear:     ", linear.summary.test.mae.mean.toFixed(1));

const boosting = await new GradientBoostingRegressor().train(
  "pm2.5",
  train,
  options,
);
console.log("Boosting:   ", boosting.summary.test.mae.mean.toFixed(1));
// #endregion

// #region trap
import { RandomForestRegressor } from "spinoml";

const forest = new RandomForestRegressor({
  nEstimators: 50,
  maxDepth: 12,
  minSamplesLeaf: 10,
  seed: 42,
});
const wrong = await forest.train("pm2.5", train, { features, seed: 42 });
const right = await forest.train("pm2.5", train, options);
console.log("Random split:", wrong.summary.test.mae.mean.toFixed(1));
console.log("Later hours: ", right.summary.test.mae.mean.toFixed(1));
// #endregion

// #region test
const output = await boosting.model.predict(test);
console.log("Same as now:", naiveError(test).toFixed(1));
console.log("Boosting:   ", output.metrics.values.mae.value.toFixed(1));
// #endregion

// #region chart
import { Chart } from "spinoml";

const week = await boosting.model.predict(test, { start: 1000, stop: 1240 });
const hours = test.rows({ start: 1000, stop: 1240 });
const curves = hours.map((row, hour) => ({
  hour,
  measured: row["pm2.5"],
  predicted: week.predictions[hour],
}));
const chart = await Chart.create(
  "line",
  { dataset: await Dataset.fromRows(curves) },
  {
    columns: ["measured", "predicted"],
    options: { xColumn: "hour" },
    title: "PM2.5 during ten days of the test part",
  },
);
await chart.save("ten-days.svg", { widthMm: 160, heightMm: 90 });
// #endregion

// #region forecast
await boosting.model.save("air.json");

const recent = air.rows({ start: -48 });
const last = recent.at(-1);
const nextHours = Array.from({ length: HOURS }, (_, i) => {
  const date = new Date(Date.UTC(last.year, last.month - 1, last.day, last.hour + i + 1));
  return {
    ...last,
    No: last.No + i + 1,
    year: date.getUTCFullYear(),
    month: date.getUTCMonth() + 1,
    day: date.getUTCDate(),
    hour: date.getUTCHours(),
    "pm2.5": null,
  };
});
const rows = [...recent, ...nextHours];
const forecast = await boosting.model.predict(rows, { start: -HOURS });
console.log(forecast.predictions.map(Math.round).join(", "));
// #endregion
