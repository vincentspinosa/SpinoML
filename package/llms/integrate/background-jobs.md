# Background jobs, progress and cancellation

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Background jobs, progress and cancellation

A prediction takes milliseconds. A training can take seconds or hours. This page shows how to follow it, stop it, and run it apart from the requests of your users.

### Follow the progress

**train** starts at once and returns a run. Read its progress in a loop, then await its result:

```ts
import { DataScript, Dataset, GradientBoostingClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = await DataScript.load("customers_script.json");
const run = new GradientBoostingClassifier({ nEstimators: 300 }).train("churned", dataset, { script });
for await (const progress of run) {
  console.log(progress.stage, `${progress.done}/${progress.total}`);
}
const result = await run;
console.log(result.summary.test);
```

`run.on("progress", callback)` does the same with a function, and `run.on("epoch", callback)` gives the loss of each epoch of a neural network.

### Stop it

`run.cancel()` stops a training. With an `AbortSignal`, the same signal can stop several things at once: **train**, **search**, **predict**, `script.run` and `Chart.create` all take one.

```ts
import { CancelledError, DataScript, Dataset, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = await DataScript.load("customers_script.json");
const signal = AbortSignal.timeout(60_000);
try {
  const result = await new RandomForestClassifier({ nEstimators: 1000 }).train("churned", dataset, { script, signal });
  console.log(result.summary.test);
} catch (error) {
  if (error instanceof CancelledError) console.log("Stopped after one minute.");
  else throw error;
}
```

### Trainings in a server

A request must not wait for a training. Start it, answer with an identifier, and let the page ask where it stands:

```ts
import { randomUUID } from "node:crypto";
import { Dataset, RandomForestClassifier, type TrainingProgress, type TrainingRun } from "spinoml";

interface Job {
  run: TrainingRun;
  progress: TrainingProgress | null;
  state: "running" | "done" | "failed";
  accuracy?: unknown;
  error?: string;
}
const jobs = new Map<string, Job>();

export async function startTraining(csv: Uint8Array, target: string): Promise<string> {
  const dataset = await Dataset.fromBuffer(csv);
  const id = randomUUID();
  const run = new RandomForestClassifier().train(target, dataset);
  const job: Job = { run, progress: null, state: "running" };
  jobs.set(id, job);
  run.on("progress", (progress: TrainingProgress) => (job.progress = progress));
  run.then(
    async (result) => {
      await result.model.save(`models/${id}.json`);
      job.accuracy = result.summary.test?.accuracy;
      job.state = "done";
    },
    (error: Error) => {
      job.error = error.message;
      job.state = "failed";
    },
  );
  return id;
}

export function trainingState(id: string) {
  const job = jobs.get(id);
  return job ? { state: job.state, progress: job.progress, accuracy: job.accuracy, error: job.error } : null;
}

export const stopTraining = (id: string) => jobs.get(id)?.run.cancel();
```

Three routes are enough: one that starts, one that gives the state, one that stops. The page calls the second one every second and draws a progress bar.

Trainings started while every worker thread is busy wait for their turn. The jobs above live in the memory of the server: they are lost if it restarts.

### A separate process

For long trainings, or many of them, run them outside the server that answers your users: a scheduled task, or a worker that reads a queue such as BullMQ. A training is an ordinary script that ends by itself:

```ts
import { Dataset, DataScript, GradientBoostingClassifier } from "spinoml";

const stop = new AbortController();
for (const name of ["SIGINT", "SIGTERM"] as const) process.once(name, () => stop.abort());

const dataset = await Dataset.load("customers.csv");
const script = await DataScript.load("customers_script.json");
const result = await new GradientBoostingClassifier().train("churned", dataset, { script, signal: stop.signal });
await result.model.save("model.json");
await result.saveReport("report.html");
```

The whole example is in [examples/apps/background-job](https://github.com/vincentspinosa/SpinoML/tree/main/examples/apps/background-job).

### Continue after a stop

A neural network (`MLP`) can write its state while it trains, and continue later from there, even after a restart: see [Pause and resume](llms/models/train.md).
