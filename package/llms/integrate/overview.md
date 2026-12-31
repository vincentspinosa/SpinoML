# SpinoML in an application

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Integrate SpinoML in an application

SpinoML runs inside your application, as any npm package: there is no service to call, no account and no key. This section shows how to put it in a real application, one page per subject.

### What runs where

| Part of your application | What it does with SpinoML |
|---|---|
| The server (Node.js), or the main process of a desktop application | Imports `spinoml`: loads data, trains, predicts, computes charts |
| The interface (web page, window) | Sends rows, receives JSON, and draws it with your own components |

SpinoML does not run in the web page itself. The computations run on worker threads, so a training does not block your server.

### The usual path

1. Train a model once, in a script or a background job, and save it: `result.model.save("model.json")`.
2. Load it when the server starts: `Model.load("model.json")`, then `model.warmUp()`.
3. Predict the rows of each request: `model.predict(rows)`.

```ts
import { Model } from "spinoml";

const model = await Model.load("model.json");
await model.warmUp();
const output = await model.predict({ age: 42, city: "Paris", income: 38000 });
console.log(output.predictions[0], output.proba?.[0]);
```

Two things to remember:

- Keep the model in memory. Load it once, not at every request.
- Send it the rows as they are. It holds the preparation of its training data, with the values learned then, and applies it to each row: see [Give new data as they are](llms/models/predict.md).

### The pages

- [Predict from JSON rows](llms/integrate/json-rows.md): give the rows of a request, send the answer back
- [Validate the input](llms/integrate/validation.md): check a request, or build a form, from the model itself
- [An HTTP API](llms/integrate/http-api.md): a complete server
- [Next.js](llms/integrate/nextjs.md) and [Electron](llms/integrate/electron.md)
- [Background jobs, progress and cancellation](llms/integrate/background-jobs.md): trainings that take time
- [Store models and datasets](llms/integrate/storage.md): in a database or in object storage
- [Display results and charts](llms/integrate/display.md): in your own interface
- [Speed and memory](llms/integrate/performance.md)
- [Bundlers](llms/integrate/bundlers.md) and [Deploy](llms/integrate/deploy.md)

Five small applications, ready to run, are in the [examples/apps](https://github.com/vincentspinosa/SpinoML/tree/main/examples/apps) folder of the source code: an HTTP server, Next.js, Electron, a background job, and `require()`.
