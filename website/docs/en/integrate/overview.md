SpinoML runs inside your application, as any npm package: there is no service to call, no account and no key. This section shows how to put it in a real application, one page per subject.

## What runs where {#where}

| Part of your application | What it does with SpinoML |
|---|---|
| The server (Node.js), or the main process of a desktop application | Imports `spinoml`: loads data, trains, predicts, computes charts |
| The interface (web page, window) | Sends rows, receives JSON, and draws it with your own components |

SpinoML does not run in the web page itself. The computations run on worker threads, so a training does not block your server.

## The usual path {#path}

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
- Send it the rows as they are. It holds the preparation of its training data, with the values learned then, and applies it to each row: see [Give new data as they are](#/docs/models/predictions#what-to-give).

## The pages {#pages}

- [Predict from JSON rows](#/docs/integrate/json-rows): give the rows of a request, send the answer back
- [Validate the input](#/docs/integrate/validation): check a request, or build a form, from the model itself
- [An HTTP API](#/docs/integrate/http-api): a complete server
- [Next.js](#/docs/integrate/nextjs) and [Electron](#/docs/integrate/electron)
- [Background jobs, progress and cancellation](#/docs/integrate/background-jobs): trainings that take time
- [Store models and datasets](#/docs/integrate/storage): in a database or in object storage
- [Display results and charts](#/docs/integrate/display): in your own interface
- [Speed and memory](#/docs/integrate/performance)
- [Bundlers](#/docs/integrate/bundlers) and [Deploy](#/docs/integrate/deploy)

Five small applications, ready to run, are in the [examples/apps](https://github.com/vincentspinosa/SpinoML/tree/main/examples/apps) folder of the source code: an HTTP server, Next.js, Electron, a background job, and `require()`.
