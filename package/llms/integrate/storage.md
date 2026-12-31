# Store models and datasets

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Store models and datasets

A trained model is a JSON object. It can be a file, a line in a database, or an object in a storage service. It holds its preparation steps, with the values that they learned: to predict, there is no script to store next to it. Nothing below writes a file.

### A model

```ts
import { Dataset, LogisticRegression, Model } from "spinoml";

const result = await new LogisticRegression().train("diagnosis", await Dataset.tutorial());
const text = JSON.stringify(result.model.toJSON());

const model = await Model.fromJSON(text);
console.log(model.target, model.featureNames);
```

`Model.fromJSON` takes the object, its text or its bytes, so it reads whatever your storage gives back. It checks the content, and throws `ModelFormatError` when it is not a model.

#### PostgreSQL

With [pg](https://node-postgres.com):

```js
await db.query("INSERT INTO models (name, content) VALUES ($1, $2)", ["churn", text]);

const { rows } = await db.query("SELECT content FROM models WHERE name = $1", ["churn"]);
const model = await Model.fromJSON(rows[0].content);
```

> [!TIP]
> Use a `text` column rather than `jsonb`. A `jsonb` column stores the same values, but orders the keys its own way, and refuses very large objects.

#### Object storage

Amazon S3 and compatible services:

```js
import { GetObjectCommand, PutObjectCommand, S3Client } from "@aws-sdk/client-s3";

const s3 = new S3Client();
await s3.send(new PutObjectCommand({ Bucket: "my-models", Key: "churn.json", Body: text }));

const stored = await s3.send(new GetObjectCommand({ Bucket: "my-models", Key: "churn.json" }));
const model = await Model.fromJSON(await stored.Body.transformToByteArray());
```

Read the model once, and keep it in memory: not at every prediction.

### Several models

When each customer has their own model, keep the most used ones in memory:

```ts
import { Model, type TrainedModel } from "spinoml";

const MAX_MODELS = 50;
const loaded = new Map<string, Promise<TrainedModel>>();

export function getModel(name: string, read: (name: string) => Promise<string>): Promise<TrainedModel> {
  const model = loaded.get(name) ?? read(name).then((text) => Model.fromJSON(text));
  loaded.delete(name);
  loaded.set(name, model);
  if (loaded.size > MAX_MODELS) loaded.delete(loaded.keys().next().value!);
  model.catch(() => loaded.delete(name));
  return model;
}
```

The size of a model depends on its kind: a few kilobytes for a logistic regression, several megabytes for a large forest.

### The other objects

| To keep | Gives an object or a text | Reads it back |
|---|---|---|
| A trained model | `trainedModel.toJSON()` | `Model.fromJSON(value)` |
| A preprocessing script | `script.toJSON()` | `DataScript.fromJSON(value)` |
| A model's settings | `model.toConfig()` | `Model.fromConfig(object)` |
| A training's settings | `result.toTrainingConfig()` | `train(…, { config: object })` |
| A paused training | `run.checkpointJSON()` | `train(…, { resumeFrom: object })` |
| The predictions of several models | `predictionRun.toJSON()` | `PredictionRun.fromJSON(value)` |
| A dataset | `dataset.toCsvText()` | `Dataset.fromText(text)` |
| Metrics, to show again | `result.toJSON()` | your interface |

A dataset read again from CSV text has its types detected again. Keep `dataset.columns` next to the text, and give it back in **columns** and **roles**, when a type was chosen by hand.

### Versions

Every object holds its format's version. Keep the version of the package that made it too: `SpinoML.version`. A model file made by a newer major version of the format is refused with a clear error, never read wrongly.
