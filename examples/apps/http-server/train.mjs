// Trains the model once and writes model.json: npm run train
import { Dataset, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.tutorial();
const result = await new RandomForestClassifier().train("diagnosis", dataset, {
  features: { include: ["radius_mean", "texture_mean", "smoothness_mean", "concavity_mean"] },
});
await result.model.save("model.json");
console.log("Accuracy on the test rows:", result.summary.test.accuracy.mean);
