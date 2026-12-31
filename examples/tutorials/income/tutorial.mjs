// #region load
import { readFile } from "node:fs/promises";
import { Dataset } from "spinoml";

const names = [
  "age",
  "work_class",
  "weight",
  "education",
  "education_years",
  "marital_status",
  "occupation",
  "relationship",
  "race",
  "sex",
  "capital_gain",
  "capital_loss",
  "hours_per_week",
  "country",
  "income",
];
const rows = await readFile("adult.data", "utf8");
const people = await Dataset.fromText(`${names.join(",")}\n${rows}`, {
  target: "income",
});
console.log(people.nRows, "people");
console.table(people.profile.targetFrequencies.classes);
// #endregion

// #region missing
console.log(people.profile.missingByColumn);
// #endregion

// #region split
import { splitTrainValTest } from "spinoml/preprocessing";

const { train, validation, test } = await splitTrainValTest(people, {
  validation: 0.2,
  test: 0.2,
  stratify: "target",
  seed: 42,
});
console.log(train.nRows, validation.nRows, test.nRows);
// #endregion

// #region prepare
import { DataScript } from "spinoml";

const prepare = () =>
  new DataScript("Prepare the answers")
    .add("impute_simple", {
      columns: ["work_class", "occupation", "country"],
      strategy: "constant",
      fillValue: "Unknown",
    })
    .add("target_encode", { columns: ["occupation", "country"] })
    .add("one_hot", {
      columns: ["work_class", "marital_status", "relationship"],
    });

const options = {
  features: { exclude: ["weight", "education", "race", "sex"] },
  validationData: validation,
  seed: 42,
};
// #endregion

// #region first
import { GradientBoostingClassifier } from "spinoml";

const model = new GradientBoostingClassifier();
const first = await model.train("income", train, {
  ...options,
  script: prepare(),
});

const show = (name, { accuracy, precision, recall }) =>
  console.log(
    name.padEnd(20),
    `accuracy ${accuracy.mean.toFixed(3)}`,
    `precision ${precision.mean.toFixed(3)}`,
    `recall ${recall.mean.toFixed(3)}`,
  );
show("Always the majority", first.baselineSummary.test);
show("Gradient boosting", first.summary.test);
// #endregion

// #region smote
const everyColumn = { rules: [{ by: "type", types: ["numeric"] }] };
const balanced = await model.train("income", train, {
  ...options,
  script: prepare().add("smote", { columns: everyColumn, seed: 42 }),
});
show("With SMOTE", balanced.summary.test);
// #endregion

// #region reliability
import { Chart } from "spinoml";

for (const [name, result] of Object.entries({ first, balanced })) {
  const chart = await Chart.create(
    "reliability",
    { result },
    { title: name === "first" ? "Without SMOTE" : "With SMOTE" },
  );
  await chart.save(`reliability-${name}.svg`, { widthMm: 95, heightMm: 85 });
}
// #endregion

// #region threshold
const quick = { extrapolation: false };
for (const threshold of [0.5, 0.4, 0.3, 0.2]) {
  const output = await first.model.predict(validation, { ...quick, threshold });
  const { precision, recall } = output.metrics.values;
  console.log(
    `threshold ${threshold}`,
    `precision ${precision.value.toFixed(3)}`,
    `recall ${recall.value.toFixed(3)}`,
  );
}

const curve = await Chart.create(
  "threshold",
  { result: first },
  { title: "Precision and recall for each threshold" },
);
await curve.save("threshold.svg", { widthMm: 150, heightMm: 95 });
// #endregion

// #region test
const final = await first.model.predict(test, { threshold: 0.3 });
for (const name of ["precision", "recall"]) {
  const { value, ci } = final.metrics.values[name];
  console.log(
    `${name} ${value.toFixed(3)}`,
    `(between ${ci.low.toFixed(3)} and ${ci.high.toFixed(3)})`,
  );
}

const matrix = await Chart.create(
  "confusion",
  { output: final },
  { title: "Test part, threshold 0.3" },
);
await matrix.save("confusion.svg", { widthMm: 110, heightMm: 90 });
// #endregion

// #region use
await first.model.save("income.json");
await first.saveOutputs("income-outputs.json");

const person = {
  age: 47,
  work_class: "Private",
  education_years: 14,
  marital_status: "Married-civ-spouse",
  occupation: "Exec-managerial",
  relationship: "Husband",
  capital_gain: 0,
  capital_loss: 0,
  hours_per_week: 45,
  country: "United-States",
};
const answer = await first.model.predict(person, { threshold: 0.3 });
console.log(answer.predictions[0], answer.proba[0][1].toFixed(2));

const { columns } = await first.model.inputSchema();
console.log(columns.map((column) => column.name).join(", "));
// #endregion
