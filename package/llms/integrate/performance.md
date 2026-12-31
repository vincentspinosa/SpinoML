# Speed and memory

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Speed and memory

### How it runs

Computations run on worker threads, each with its own copy of the engine. By default there is one per processor core, minus one, and they start with the first computation. One training or prediction uses one thread; the others serve the other requests. When all are busy, computations wait for their turn.

```ts
import { SpinoML } from "spinoml";

SpinoML.configure({ workers: 2 });
await SpinoML.ready();
console.log(SpinoML.version);
```

- Fewer workers when your server does other heavy work, or has little memory.
- More workers than cores brings nothing.
- Idle workers never keep a script running. `SpinoML.close()` stops everything at once.

### Fast predictions

- Load the model once, and call `await model.warmUp()` when the server starts. Each worker receives the model once, and keeps it.
- Send several rows in one call rather than one call per row: 1,000 rows take far less than 1,000 times one row.
- Skip what you do not use. `{ metrics: false }` skips the metrics, computed only when the rows hold the target. `{ extrapolation: false }` skips the search for unusual rows, often the longest part on many rows. The predictions are the same.

```ts
import { Model } from "spinoml";

const model = await Model.load("model.json");
await model.warmUp();
const output = await model.predict("new_customers.csv", { metrics: false, extrapolation: false });
console.log(output.predictions.length);
```

As an order of magnitude, on a small Linux virtual machine, one row takes less than one millisecond after **warmUp**, for a logistic regression as for a random forest of 100 trees.

### Large files

- Load a dataset once and reuse it: a worker keeps the last ones it received.
- To train with several models, start them together: `Promise.all(models.map((model) => model.train(target, dataset)))`. Each one takes a thread.
- [Capacity](llms/info.md) gives the time and the memory of each model and step, for growing numbers of rows.

### Memory

One engine can use up to 4 GB, the limit of 32-bit WebAssembly. A dataset and the model trained on it must fit in it. As a rule of thumb, a numeric column takes 8 bytes per row: 1 million rows and 50 columns are 400 MB, and a training needs several times the size of its data.

- `model.preflight(target, dataset)` estimates the memory of a training before running it.
- Several workers use several engines: 4 trainings of 1 GB need 4 GB.
- A worker whose engine has grown large is replaced after its computation, and its memory goes back to the system.
- A dataset too large for the limit: train on a sample of the rows (`sampleRows`), or keep fewer columns.

Going beyond this limit is the first item of SpinoML's roadmap.
