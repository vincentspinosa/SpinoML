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

SpinoML keeps the data in memory. With the default settings, count on 25 million values (rows × columns), and on 10 million for **fixData**. These tables were measured on a Mac with 8 GB of memory:

| What was done | Table | Time: reading + the rest |
|---|---|---|
| Read a CSV file | 5 million rows, 10 columns | 2 min 30 s |
| Prepare the data with a script, then train a linear or a logistic regression | 2.5 million rows, 10 columns | 50 s + 1 min |
| Train a linear regression on many columns | 250,000 rows, 100 columns | 1 min 20 s + 22 s |
| Repair the data with **fixData** | 1 million rows, 10 columns | 20 s + 1 min 45 s |
| Train a random forest of 100 trees without **maxDepth**, and save it | 400,000 rows, 10 columns | 8 s + 2 min 25 s |

`npm run limits`, in the [repository](https://github.com/vincentspinosa/SpinoML), tries the same tables on your computer.

Three limits explain these numbers:

1. The memory that Node.js gives to a program: 2 GB by default, or 4 GB on a computer with 16 GB or more. It is the limit of most work: about 12 million values for each GB. To give more, start your program with `node --max-old-space-size=8000 app.js` (in MB). Reading a file needs no setting: it can use up to half of the memory of the computer.
2. The longest text in Node.js: 512 MB. A larger CSV file can't be read: split it into smaller ones. In the same way, a model whose file would be larger can't be saved, which happens only with forests of many deep trees.
3. The engine: 4 GB for each training, the limit of 32-bit WebAssembly. Most trainings use far less: [Capacity](llms/info.md) gives the memory and the time of each model.

Data that needs more memory throws [MemoryLimitError](llms/errors.md), which says how much is needed and how to give it. Your program keeps running.

To use less memory:

- Keep only the columns that you need, or train on a part of the rows (`sampleRows`).
- Make the trees of a forest smaller, with **maxDepth**, **minSamplesLeaf** or **maxLeafNodes**.
- Start fewer trainings at the same time: each one takes its own memory.

`model.preflight(target, dataset)` gives the size of the data and warns when it is large, without training. A worker whose engine has grown large is replaced after its computation, and its memory goes back to the system.

Going beyond these limits is the first item of SpinoML's roadmap.
