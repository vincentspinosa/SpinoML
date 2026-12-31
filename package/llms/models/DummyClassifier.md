# DummyClassifier

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`DummyClassifier` is the model `dummy_classifier`: predicts the most frequent training class; probabilities are the training class frequencies (sklearn strategy 'prior').

A baseline: any model worth keeping does better.

Matches `sklearn.dummy.DummyClassifier(strategy='prior')`.

Task: Classification. Supports probabilities.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new DummyClassifier(params?: DummyClassifierParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

None.

## Example

```ts
import { DummyClassifier } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new DummyClassifier();
const result = await model.train("churned", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
