// A logistic regression on the data of this tutorial, for compare.py: its probabilities and the rows of each part.
import { readFile, writeFile } from "node:fs/promises";
import { DataScript, Dataset, LogisticRegression } from "spinoml";
import { splitTrainValTest } from "spinoml/preprocessing";

const names = "age,work_class,weight,education,education_years,marital_status,occupation,relationship,race,sex,capital_gain,capital_loss,hours_per_week,country,income";
const lines = (await readFile("adult.data", "utf8")).split("\n").filter((line) => line.trim());
const people = await Dataset.fromText(`row,${names}\n${lines.map((line, row) => `${row},${line}`).join("\n")}`, { target: "income" });
const { train, test } = await splitTrainValTest(people, { validation: 0.2, test: 0.2, stratify: "target", seed: 42 });
const script = new DataScript("Every category as columns")
  .add("impute_simple", { columns: ["work_class", "occupation", "country"], strategy: "constant", fillValue: "Unknown" })
  .add("one_hot", { columns: ["work_class", "marital_status", "relationship", "occupation", "country"] })
  .add("scale_standard", { columns: ["age", "education_years", "capital_gain", "capital_loss", "hours_per_week"] });
const { model } = await new LogisticRegression({ tol: 1e-10, maxIter: 10000 }).train("income", train, { script, features: { exclude: ["row", "weight", "education", "race", "sex"] }, protocol: { kind: "none" } });
const { proba, classLabels } = await model.predict(test, { extrapolation: false });
const rows = (part) => part.rows().map((r) => r.row);
await writeFile("compare.json", JSON.stringify({ train: rows(train), test: rows(test), proba: proba.map((p) => p[classLabels.indexOf(">50K")]) }));
