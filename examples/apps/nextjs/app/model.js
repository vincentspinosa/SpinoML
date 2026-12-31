// Server only: the model, trained once when it is first needed. A real application loads a saved one:
//   Model.load("model.json"), or Model.fromJSON(text) from a database.
import { Dataset, LogisticRegression } from "spinoml";

let training = null;

export function trainedModel() {
  training ??= (async () => {
    const dataset = await Dataset.tutorial();
    return new LogisticRegression().train("diagnosis", dataset, {
      features: { include: ["radius_mean", "texture_mean"] },
    });
  })();
  return training;
}
