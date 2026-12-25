```bash
npm install spinoml
```

## Requirements {#requirements}

- **Node.js 22 or later**, on Linux, macOS or Windows. Nothing else: the engine is WebAssembly, shipped in the package, with no native build step.
- **ES modules**: import the package with `import` (`import { Dataset } from "spinoml/data"`). `require()` is not supported. In a project, set `"type": "module"` in `package.json`, or use `.mjs` / `.mts` files.
- **TypeScript**: the type declarations are included; no `@types` package is needed. The examples of this Documentation are TypeScript, and run as JavaScript once their type annotations are removed.

## The modules {#modules}

| Import | What it holds |
|---|---|
| `spinoml` | Everything below except the preprocessing functions, plus `SpinoML` and the error classes |
| `spinoml/data` | `Dataset`, `DataScript`, `Data`, `fixData`, cells, printing and profiles |
| `spinoml/preprocessing` | The preprocessing functions, and one sub-module per category (`spinoml/preprocessing/scaling`…) |
| `spinoml/models` | `Model`, the 26 model classes, training, search, trained models and predictions |
| `spinoml/charts` | `Chart`, `Dashboard`, `listChartKinds` |

## Optional packages {#optional}

SVG, CSV, JSON and HTML charts need nothing more. PNG and PDF exports need optional packages, installed only if you use them:

```bash
npm install @resvg/resvg-js jpeg-js
```

`@resvg/resvg-js` renders PNG, and PDF needs it and `jpeg-js`. Without them, saving a `.png` or `.pdf` throws `OptionalDependencyError`, which names the package to install.

## The command line {#cli}

The package installs the `spinoml` command: `npx spinoml --help` in a project, or `spinoml --help` after `npm install -g spinoml`. See [Command line](#/docs/nodejs/cli).

## Worker threads and memory {#workers}

Computations run on worker threads, each with its own engine: by default one per processor core, minus one. Your code is never blocked, and several trainings or predictions run at once. `SpinoML.configure({ workers })` sets their number (see [SpinoML](#/docs/nodejs/spinoml/SpinoML)).

The engine is 32-bit WebAssembly: one engine handles at most 4 GB of memory, so a single dataset and the model trained on it must fit in 4 GB. One training uses one processor core.

## Offline and private {#privacy}

SpinoML makes no network request: no telemetry, no analytics, no licence check. Your data is read from your files and written to the files you name, nowhere else. It works with the network turned off.
