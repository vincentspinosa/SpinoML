# The runtime

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## SpinoML

`SpinoML` is an object (not a class) that controls the runtime. Computations run on a pool of worker threads, each with its own copy of the WebAssembly engine, so several trainings or predictions run at once and your code is never blocked. The pool starts on first use: you do not need to call anything first.

- **configure** sets the number of worker threads.
- **ready** loads the engine ahead of time.
- **close** stops the worker threads (a script then exits at once).
- **version** says which package and engine run.

Properties and methods:
- **version** (`VersionInfo`): The package's and the engine's versions.
  - **package** (`string`): The package's version.
  - **engine** (`string`): The engine's version.
  - **engineIdentity** (`string | null`): The running engine's identity (version reported by the binary, SIMD), or null before it is loaded.

Example:
```ts
import { SpinoML } from "spinoml";

SpinoML.configure({ workers: 4 });
await SpinoML.ready();
console.log(SpinoML.version);
await SpinoML.close();
```

## SpinoML › configure

Sets the worker pool's size. Call it before the computations start (or after they end): while computations run, it throws `OptionError`.

Signature:
```ts
SpinoML.configure(options?: ConfigureOptions): void;
```

Parameters:
- **options** (`ConfigureOptions`; optional, default `{}`): The pool's settings.
  - **workers** (`number`; optional, default the number of CPUs − 1, at least 1): How many worker threads. Each has its own engine. A whole number ≥ 1. One computation uses one thread.
  - **maxJobsPerWorker** (`number | null`; optional, default `null`): Replace a worker thread after this many computations. `null`: only when its engine has grown large in memory. A whole number ≥ 1.
  - **enginePath** (`string | null`; optional, default `null`): Read the engine from this file instead of the copy the package holds. Only for special bundles: see [Bundlers](llms/integrate/bundlers.md). The file is `dist/engine/spinoml-engine.wasm` in the package.
  - **workerPath** (`string | null`; optional, default `null`): Read the worker threads' program from this file instead of the copy the package holds. Only for special bundles: see [Bundlers](llms/integrate/bundlers.md). The file is `dist/runtime/worker-host.cjs` in the package.

Returns:
- **result** (`void`): Nothing.

Example:
```ts
import { SpinoML } from "spinoml";

SpinoML.configure({ workers: 2, maxJobsPerWorker: 20 });
```

## SpinoML › ready

Loads the engine on this thread and on the worker threads, so the first computation does not wait for it. The engine loads by itself on first use otherwise. A failure throws `EngineError`.

Signature:
```ts
SpinoML.ready(): Promise<void>;
```

Returns:
- **result** (`Promise<void>`): Resolves when the engine is loaded.

Example:
```ts
import { SpinoML } from "spinoml";

await SpinoML.ready();
console.log(SpinoML.version.engineIdentity);
```

## SpinoML › close

Stops the worker threads; queued and running computations fail with `CancelledError`. The pool starts again on the next computation. Idle workers never keep Node.js running, so `close` is only needed to stop work in progress.

Signature:
```ts
SpinoML.close(): Promise<void>;
```

Returns:
- **result** (`Promise<void>`): Resolves when the threads have stopped.

Example:
```ts
import { SpinoML } from "spinoml";

await SpinoML.close();
```
