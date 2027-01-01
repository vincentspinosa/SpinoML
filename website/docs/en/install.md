```bash
npm install spinoml
```

## Requirements {#requirements}

- Node.js 22.12 or later, on Linux, macOS or Windows. Nothing else: the engine is WebAssembly, held in the package, with no native build step.
- `import` and `require` both work: `import { Dataset } from "spinoml"`, or `const { Dataset } = require("spinoml")`. The examples of this Documentation use `import` and `await` at the top of a file: in a project, set `"type": "module"` in `package.json`, or use `.mjs` / `.mts` files.
- TypeScript: the type declarations are included. The examples of this Documentation are TypeScript, and run as JavaScript once their type annotations are removed.

The package runs in Node.js, not in a web page. An application with a web interface calls it from its server: see [Integrate SpinoML in an application](#/docs/integrate).

## The modules {#modules}

| Import | What it holds |
|---|---|
| `spinoml` | Everything below except the preprocessing functions, plus `SpinoML` and the error classes |
| `spinoml/data` | `Dataset`, `DataScript`, `Data`, `fixData`, printing and profiles |
| `spinoml/preprocessing` | The preprocessing functions, and one sub-module per category (`spinoml/preprocessing/scaling`…) |
| `spinoml/models` | `Model`, the model classes, training, search, trained models and predictions |
| `spinoml/charts` | `Chart`, `listChartKinds` |

Each part loads only what it needs: importing `spinoml/data` loads neither the models nor the charts.

## Optional packages {#optional}

SVG, CSV, JSON and HTML charts need nothing more. PNG and PDF images need optional packages, installed only if you use them:

```bash
npm install @resvg/resvg-js jpeg-js
```

`@resvg/resvg-js` draws the PNG images. PDF files need both packages. Without them, saving a `.png` or `.pdf` throws `OptionalDependencyError`, which names the package to install.

## Worker threads and memory {#workers}

Computations run on worker threads, each with its own engine: by default one per processor core, minus one. Your code is never blocked, and several trainings or predictions run at once. `SpinoML.configure({ workers })` sets their number (see [SpinoML](#/docs/spinoml/SpinoML)).

The data is kept in memory. With the default settings, count on 25 million values (rows × columns), for example 2.5 million rows and 10 columns. [Speed and memory](#/docs/integrate/performance#memory) says what sets this limit, and how to go further. One training uses one processor core.

## Offline and private {#privacy}

SpinoML makes no network request: no telemetry, no analytics, no licence check. Your data is read from your files or your memory, and written only to the files you name. It works with the network turned off.
