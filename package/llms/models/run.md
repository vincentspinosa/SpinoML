# TrainingRun and SearchRun

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## TrainingRun

```ts
import { TrainingRun } from "spinoml/models";
```

A `TrainingRun` is what `model.train(...)` returns: the training runs on a worker thread while your code goes on. `await trainingRun` gives the `TrainingResult` (or throws the training's error, `CancelledError` after a cancel).

**on** follows its events (progress, epochs, messages, checkpoints). A training that can pause (the MLP trained in epochs: see **pausable**) can **pause** at its next checkpoint, write a checkpoint file, and **resume** on the same trajectory; any training can **cancel**.

Example:
```ts
import { MLP } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new MLP({ optimizer: "adam", epochs: 300 });
const trainingRun = model.train("churned", trainingDataset, { features, checkpoint: { everyEpochs: 50, directory: "checkpoints" } });
trainingRun.on("epoch", (epochInfo: { epoch: number; loss: number }) => console.log(epochInfo.epoch, epochInfo.loss));
const result = await trainingRun;
console.log(result.history);
```

## TrainingRun › Instantiate

```ts
import { TrainingRun } from "spinoml/models";
```

A TrainingRun has no public constructor: `model.train(...)` returns it. The type is exported for your annotations.

Properties and methods:
- **state** (`RunState`): Where it stands.
  - `"queued"`: It waits for a free worker thread.
  - `"running"`: It runs.
  - `"pausing"`: It will pause at its next checkpoint.
  - `"paused"`: It is paused: **resume** continues it.
  - `"completed"`: It is finished, and its result is ready.
  - `"cancelled"`: It was stopped.
  - `"failed"`: It ended with an error.
- **warnings** (`string[]`): The messages known so far (training configuration, preprocessing; the engine's at the end).
- **checkpoint** (`TrainingCheckpointInfo | null`): The last checkpoint (null before the first).
  - **path** (`string | null`): The file written; null when there is none.
  - **epoch** (`number`): The epochs done.
  - **epochs** (`number`): The epochs asked for.
  - **fit** (`number`): Which training of the model it is, from 0: a cross-validation has several.
  - **finishedFits** (`number`): The trainings of the model already finished.
  - **savedAt** (`string`): When (ISO 8601).
- **pausable** (`boolean`): This training can pause and write checkpoints.
- `on(event: string, callback): this`: Follow an event.
  - **progress** (`TrainingProgress`): The training moved forward.
    - (Its fields: in llms/models/train.md, under Model › train › options › onProgress.)
  - **epoch** (`object`): The neural network finished an epoch.
    - **epoch** (`number`): The epoch finished, from 1.
    - **epochs** (`number | null`): The epochs asked for.
    - **loss** (`number`): Its loss.
    - **history** (`number[]`): The losses since the start.
  - **log** (`string`): A message about the settings, the preparation or the training.
  - **checkpoint** (`TrainingCheckpointInfo`): A checkpoint was reached.
    - (Its fields: above, under TrainingRun › Instantiate › checkpoint.)
  - **paused** (`TrainingCheckpointInfo`): The training is paused at this checkpoint.
    - (Its fields: above, under TrainingRun › Instantiate › checkpoint.)
  - **resumed** (`object`): The training continues.
    - **epoch** (`number`): The epoch it continues from.
    - **epochs** (`number`): The epochs asked for.
- `pause(): Promise<TrainingCheckpointInfo | null>`: Pause at the next checkpoint.
- `resume(): Promise<void>`: Continue a paused training.
- `cancel(options?: { force?: boolean }): Promise<void>`: Stop the training.
- `checkpointJSON(): Record<string, unknown> | null`: The last checkpoint's object, to store it yourself.
- `for await (const progress of trainingRun)`: The progress, until the training ends.
- `then(onResult?, onError?)`: A TrainingRun is awaitable: `await trainingRun` gives the TrainingResult.

Example:
```ts
import { MLP } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new MLP({ optimizer: "adam", epochs: 300 });
const trainingRun = model.train("churned", trainingDataset, { features, checkpoint: { everyEpochs: 50, directory: "checkpoints" } });
console.log(trainingRun.state, trainingRun.pausable);
```

## TrainingRun › on

Calls **callback** each time the event happens. Returns the run, so calls can be chained.

Signature:
```ts
on<K extends keyof TrainingEvents>(event: K, callback: (value: TrainingEvents[K]) => void): this;
```

Parameters:
- **event** (`"progress" | "epoch" | "log" | "checkpoint" | "paused" | "resumed"`; required): The event.
  - `"progress"`: The training moved forward.
  - `"epoch"`: The neural network finished an epoch.
  - `"log"`: A message about the settings, the preparation or the training.
  - `"checkpoint"`: A checkpoint was reached.
  - `"paused"`: The training is paused at this checkpoint.
  - `"resumed"`: The training continues.
  - (Its events: above, under TrainingRun › Instantiate › on.)
- **callback** (`(value) => void`; required): The function to call, with the value of the event (above).

Returns:
- **result** (`this`): The same run (for chaining).

Example:
```ts
import { MLP } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new MLP({ optimizer: "adam", epochs: 300 });
const trainingRun = model.train("churned", trainingDataset, { features, checkpoint: { everyEpochs: 50, directory: "checkpoints" } });
trainingRun.on("log", (message: string) => console.log(message)).on("checkpoint", (checkpointInfo: { path: string | null }) => console.log(checkpointInfo.path));
await trainingRun;
```

## TrainingRun › pause

Asks the training to stop at its next checkpoint (an epoch boundary). With `checkpoint.directory`, the checkpoint is written as a file, which `train(..., { resumeFrom })` can continue later, even in another process. Only a pausable training can pause: otherwise `UnsupportedOperationError`.

Signature:
```ts
pause(): Promise<TrainingCheckpointInfo | null>;
```

Returns:
- **result** (`Promise<TrainingCheckpointInfo | null>`): The checkpoint it paused at, or null when the training ended first.
  - (Its fields: above, under TrainingRun › Instantiate › checkpoint.)

Example:
```ts
import { MLP } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new MLP({ optimizer: "adam", epochs: 300 });
const trainingRun = model.train("churned", trainingDataset, { features, checkpoint: { everyEpochs: 50, directory: "checkpoints" } });
const checkpointInfo = await trainingRun.pause();
console.log(checkpointInfo?.path);
await trainingRun.resume();
const result = await trainingRun;
console.log(result.summary);
```

## TrainingRun › resume

Continues from the checkpoint it paused at: the result is the one the training would have had without the pause.

Signature:
```ts
resume(): Promise<void>;
```

Returns:
- **result** (`Promise<void>`): Resolves when the training is running again.

Example:
```ts
import { MLP } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new MLP({ optimizer: "adam", epochs: 300 });
const trainingRun = model.train("churned", trainingDataset, { features, checkpoint: { everyEpochs: 50, directory: "checkpoints" } });
await trainingRun.pause();
await trainingRun.resume();
const result = await trainingRun;
console.log(result.summary);
```

## TrainingRun › cancel

```ts
import { MLP } from "spinoml/models";
```

Cooperative by default: the engine stops at its next check. **force** stops the worker thread at once (a new one replaces it). The run then rejects with `CancelledError`. A paused training is discarded (its checkpoint files stay).

Signature:
```ts
cancel(options?: { force?: boolean }): Promise<void>;
```

Parameters:
- **options** (`{ force?: boolean }`; optional, default `{}`): How it stops.
  - **force** (`boolean`; optional, default `false`): How fast it stops.
    - `true`: At once: the worker thread is stopped, and another one replaces it.
    - `false`: At the next check of the engine, usually within a moment.

Returns:
- **result** (`Promise<void>`): Resolves when it has stopped.

Example:
```ts
import { RandomForestClassifier } from "spinoml/models";
import { CancelledError } from "spinoml";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const trainingRun = new RandomForestClassifier().train("churned", trainingDataset, { features });
await trainingRun.cancel();
try {
  await trainingRun;
} catch (trainingError) {
  console.log(trainingError instanceof CancelledError);
}
```

## TrainingRun › checkpointJSON

Gives the last checkpoint as an object (null before the first one). Keep it anywhere, and give it to **resumeFrom** to continue the training later, in this process or another.

Signature:
```ts
checkpointJSON(): Record<string, unknown> | null;
```

Returns:
- **result** (`Record<string, unknown> | null`): The checkpoint file's object.

Example:
```ts
import { MLP } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new MLP({ optimizer: "adam", epochs: 300 });
const trainingRun = model.train("churned", trainingDataset, { features, checkpoint: { everyEpochs: 50, directory: "checkpoints" } });
await trainingRun.pause();
const storedText = JSON.stringify(trainingRun.checkpointJSON());
console.log(storedText.length);
await trainingRun.cancel();
```

## TrainingRun › for await

A TrainingRun can be read in a `for await` loop: each turn gives the training's progress, and the loop ends with the training. It throws if the training fails or is cancelled. Await the run afterwards for its result.

Signature:
```ts
for await (const progress of trainingRun) { … }
```

Returns:
- **result** (`TrainingProgress`): The progress, at each turn.
  - (Its fields: in llms/models/train.md, under Model › train › options › onProgress.)

Example:
```ts
import { RandomForestClassifier } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const trainingRun = new RandomForestClassifier().train("churned", "customers.csv", { features });
for await (const progress of trainingRun) console.log(progress.stage, progress.done, progress.total);
const result = await trainingRun;
console.log(result.summary);
```

## TrainingRun › then / catch / finally

A TrainingRun is awaitable (it implements `then`, `catch` and `finally` as a Promise does): `await trainingRun` gives the `TrainingResult`, or throws the training's error.

Signature:
```ts
then<A, B>(onResult?: (result: TrainingResult) => A, onError?: (error: unknown) => B): Promise<A | B>;
```

Parameters:
- **onResult** (`(result: TrainingResult) => A | PromiseLike<A>`; optional): Called with the result.
- **onError** (`(error: unknown) => B | PromiseLike<B>`; optional): Called with the error.

Returns:
- **result** (`Promise<A | B>`): As a Promise's then.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
console.log(result.summary);
```

## SearchRun

```ts
import { SearchRun } from "spinoml/models";
```

A `SearchRun` is what `model.search(...)` returns. `await searchRun` gives the search's result (every candidate, the best settings, the best candidate refitted, and **useBest**). It reports its progress with **on** and stops with **cancel**.

Example:
```ts
import { RandomForestClassifier } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5, 9, 15] } });
searchRun.on("progress", (progress: unknown) => console.log(progress));
const searchResult = await searchRun;
console.log(searchResult.bestParams);
```

## SearchRun › Instantiate

```ts
import { SearchRun } from "spinoml/models";
```

A SearchRun has no public constructor: `model.search(...)` returns it. Awaited, it gives the SearchResult below.

Properties and methods:
- **state** (`RunState`): Where it stands.
  - (Its values: above, under TrainingRun › Instantiate › state.)
- `on("progress", callback): this`: Follow the search's progress.
- `cancel(options?: { force?: boolean }): Promise<void>`: Stop the search.
- `for await (const progress of searchRun)`: The progress, until the search ends: as for a TrainingRun.
- `then(onResult?, onError?)`: A SearchRun is awaitable: `await searchRun` gives the SearchResult.
- **(awaited)** (`SearchResult`): What `await searchRun` gives.
  - (Its fields: in llms/models/search.md, under Model › search › result.)

Example:
```ts
import { RandomForestClassifier } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5] } });
console.log(searchRun.state);
const searchResult = await searchRun;
console.log(searchResult.trials.length);
```

## SearchRun › on

Calls **callback** with the search's progress (the candidates done so far). Returns the run.

Signature:
```ts
on(event: "progress", callback: (value: TrainingProgress) => void): this;
```

Parameters:
- **event** (`"progress"`; required): The event.
  - `"progress"`: A candidate is finished. The only event of a search.
- **callback** (`(progress: TrainingProgress) => void`; required): Called with the progress.
  - (Its fields: in llms/models/train.md, under Model › train › options › onProgress.)

Returns:
- **result** (`this`): The same run.

Example:
```ts
import { RandomForestClassifier } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5, 9] } });
searchRun.on("progress", (progress: unknown) => console.log(progress));
await searchRun;
```

## SearchRun › cancel

Stops the search (cooperative, or at once with **force**); the run rejects with `CancelledError`.

Signature:
```ts
cancel(options?: { force?: boolean }): Promise<void>;
```

Parameters:
- **options** (`{ force?: boolean }`; optional, default `{}`): How it stops.
  - **force** (`boolean`; optional, default `false`): How fast it stops.
    - `true`: At once: the worker thread is stopped, and another one replaces it.
    - `false`: At the next check of the engine, usually within a moment.

Returns:
- **result** (`Promise<void>`): Resolves when it has stopped.

Example:
```ts
import { RandomForestClassifier } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const searchRun = new RandomForestClassifier().search("churned", "customers.csv", { features, spaces: { maxDepth: [3, 5, 9] } });
await searchRun.cancel({ force: true });
console.log(searchRun.state);
```
