# Validate the input

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Validate the input

A model knows what it needs. It gives it in two forms: a standard JSON Schema, to check a request, and a description of the columns, to build a form. When you train a new model with other columns, both follow: there is nothing to write by hand.

### Check a request

`model.toJsonSchema()` describes one row. Any JSON Schema validator reads it (draft 2020-12), for example [Ajv](https://ajv.js.org): `npm install ajv ajv-formats`.

```js
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import { Model } from "spinoml";

const model = await Model.load("model.json");
const rowSchema = await model.toJsonSchema();

const ajv = new Ajv2020({ allErrors: true });
addFormats(ajv);
const isValid = ajv.compile({ type: "array", items: rowSchema, minItems: 1, maxItems: 1000 });

const rows = [{ age: "forty-two", city: "Paris" }];
if (!isValid(rows)) console.log(isValid.errors);
```

The columns are those before the preparation: a request holds an age in years and the name of a city, never scaled or encoded numbers. The schema says the type of each column, and which ones may be missing. Other keys are allowed: **predict** ignores them, unless one is the name of a column written in another way (`Income` for `income`), which it refuses. Always set a maximum number of rows: a very large request would keep your server busy.

### Build a form

`model.inputSchema()` gives the columns with what a form needs: the type, whether the field can stay empty, the choices of a list, and the range seen in training.

```ts
import { Model } from "spinoml";

const model = await Model.load("model.json");
const inputSchema = await model.inputSchema();
const fields = inputSchema.columns.map((column) => ({
  name: column.name,
  required: !column.nullable,
  input: column.categories ? "select" : column.type === "Boolean" ? "checkbox" : column.type === "Date" ? "date" : ["Integer", "Float"].includes(column.type) ? "number" : "text",
  choices: column.categories,
  hint: column.min === null ? null : `Seen in training: ${column.min} to ${column.max}`,
}));
console.log(fields);
```

**min** and **max** are the smallest and largest values seen in training. They are not limits: a value outside gives a prediction, flagged as unusual. They are `null` for a column that the model's preparation changes before using it.

### A form for a model's settings

`describeModel(algorithmId)` and `describeOperation(opId)` describe every setting of a model or of a preparation step: type, default, limits, choices and help text. They are plain JSON, ready for a settings form.

### Errors

**predict** checks the rows too. Every error of SpinoML is a `SpinoMLError` with a stable **code**, a message written for people, and **details**:

```ts
import { Model, SpinoMLError } from "spinoml";

const model = await Model.load("model.json");
try {
  await model.predict({ age: 42 });
} catch (error) {
  if (error instanceof SpinoMLError) console.log(error.code, error.message);
  else throw error;
}
```
