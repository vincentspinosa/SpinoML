# An HTTP API

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## An HTTP API

A complete prediction server with Node.js alone. It loads the model once, checks each request with the model's JSON Schema, and predicts. The whole example is in [examples/apps/http-server](https://github.com/vincentspinosa/SpinoML/tree/main/examples/apps/http-server).

### Train the model

Once, in a script of its own:

```ts
import { Dataset, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.tutorial();
const result = await new RandomForestClassifier().train("diagnosis", dataset, {
  features: { include: ["radius_mean", "texture_mean", "smoothness_mean", "concavity_mean"] },
});
await result.model.save("model.json");
```

### Serve it

```js
import http from "node:http";
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import { Model } from "spinoml";

const model = await Model.load("model.json");
await model.warmUp();
const rowSchema = await model.toJsonSchema();
const ajv = new Ajv2020();
addFormats(ajv);
const isValid = ajv.compile({ type: "array", items: rowSchema, minItems: 1, maxItems: 1000 });

const send = (response, status, body) => {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(body));
};

async function readJson(request) {
  const parts = [];
  let size = 0;
  for await (const part of request) {
    size += part.length;
    if (size > 1_000_000) throw new Error("The request is too large.");
    parts.push(part);
  }
  return JSON.parse(Buffer.concat(parts).toString("utf8"));
}

http
  .createServer(async (request, response) => {
    if (request.method !== "POST" || request.url !== "/predict") return send(response, 404, { error: "Not found" });
    let rows;
    try {
      rows = await readJson(request);
    } catch (error) {
      return send(response, 400, { error: error.message });
    }
    if (!isValid(rows)) return send(response, 400, { error: "The rows are not valid.", details: isValid.errors });
    try {
      const output = await model.predict(rows, { metrics: false });
      send(response, 200, { predictions: output.predictions, probabilities: output.proba, classLabels: output.classLabels, unusual: output.extrapolation.flagged });
    } catch (error) {
      console.error(error);
      send(response, 500, { error: "The prediction failed." });
    }
  })
  .listen(3000);
```

The rows go from the request to **predict** without any change: the model prepares them itself (see [Give new data as they are](llms/models/predict.md)).

Try it:

```bash
curl -X POST localhost:3000/predict -H "content-type: application/json" \
  -d '[{"radius_mean": 17.9, "texture_mean": 10.4, "smoothness_mean": 0.118, "concavity_mean": 0.3}]'
```

### With a framework

The same three lines go in any framework: load the model outside the handler, check the rows, predict.

#### Express

```js
import express from "express";
import { Model, SpinoMLError } from "spinoml";

const model = await Model.load("model.json");
await model.warmUp();

const app = express();
app.use(express.json({ limit: "1mb" }));
app.post("/predict", async (request, response) => {
  try {
    const output = await model.predict(request.body, { metrics: false });
    response.json({ predictions: output.predictions, probabilities: output.proba });
  } catch (error) {
    if (!(error instanceof SpinoMLError)) throw error;
    response.status(400).json({ error: error.message });
  }
});
app.listen(3000);
```

#### Fastify

Fastify checks the request itself: give it the model's JSON Schema.

```js
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import Fastify from "fastify";
import { Model } from "spinoml";

const model = await Model.load("model.json");
await model.warmUp();

const app = Fastify();
const ajv = new Ajv2020();
addFormats(ajv);
app.setValidatorCompiler(({ schema }) => ajv.compile(schema));
app.post("/predict", { schema: { body: await model.toJsonSchema() } }, async (request) => {
  const output = await model.predict(request.body, { metrics: false });
  return { prediction: output.predictions[0], probabilities: output.proba?.[0] };
});
await app.listen({ port: 3000 });
```

### Before you open it to the world

- Limit the size of a request, and its number of rows.
- Add what any public API needs: who may call it, and how often. SpinoML does not do it.
- To change the model without stopping the server, load the new one, call its **warmUp**, then replace the variable. Requests in progress finish with the old one.
