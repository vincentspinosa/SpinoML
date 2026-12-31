import { Dataset, DataScript, LogisticRegression, Model } from "spinoml";

// 1. Load your data
const patients = await Dataset.tutorial(); // or Dataset.load("patients.csv")

// 2. Prepare it, and train a model
const script = new DataScript()
  .add("drop_columns", { columns: ["id"] })
  .add("scale_standard", { columns: { rules: [{ by: "type", types: ["numeric"] }] } });
const result = await new LogisticRegression().train("diagnosis", patients, { script });
console.log("Accuracy:", result.summary.test.accuracy.mean?.toFixed(3));

// 3. Save it
await result.model.save("model.json");

// 4. Predict, anywhere in your application: rows in, JSON out
const model = await Model.load("model.json");
const [patient] = patients.rows({ start: 0, stop: 1 });
const answer = await model.predict(patient);
console.log("Diagnosis:", answer.predictions[0]);
