SpinoML is a single HTML file with everything inside: the interface, the computation engine (WebAssembly), the documentation and the tutorial dataset. On your own computer, every computation runs in your browser, on your machine. It makes no network request after the page has loaded, so it works offline.

## Using the built file {#use}

1. Build it from the code (below: it is written to `dist/index.html`). The built file is not stored in the repository.
2. Either open it directly in your browser (double-click it), or serve its folder:

```
python3 -m http.server 8000
```

then open `http://localhost:8000`.

## Working offline {#offline}

Once the page is open, SpinoML makes no network request: it works the same with the internet turned off. To make your data impossible to steal, in a proven way, open SpinoML from the file you built and disconnect your computer from the network while you work. With no network connection, there is no way for your data to leave your computer, as long as the computer itself is not compromised.

## The limits of one computer {#limits}

SpinoML computes in a browser tab, so the tab's limits apply: its WebAssembly memory is at most 4 GB (often less, depending on the browser and the computer), and the engine computes on one processor core at a time. For more speed, or to keep your own computer free during a long training, use SpinoML on a more powerful machine: see [Cloud Usage](#/docs/nocode/cloud).

## Building from source {#build}

You need **Node.js 22 or later** (the `engines` field of `package.json`). The toolchain is pinned in `package-lock.json`:

| Tool | Version |
|---|---|
| AssemblyScript | 0.28.21 |
| esbuild | 0.28.2 |
| TypeScript | 5.9.3 |
| ECharts | 6.1.0 |
| Vitest | 5.1.2 |

```
npm ci
npm run asbuild
npm run build
```

`npm run asbuild` compiles the engine to WebAssembly; `npm run build` writes `dist/index.html`.

## Running the tests {#tests}

`npm test` runs the unit and scientific tests. `npm run accuracy` runs every comparison with the reference libraries and writes the accuracy summary and the traceability matrix; it also runs one engine (`-- --engine models`), one component (`-- --engine preprocessing --component normalization`) or one test (`-- --test <file>`). The comparisons need Python 3 with the packages of `tests/accuracy/requirements.lock`:

| Package | Version of the reference environment |
|---|---|
| Python | 3.10.12 |
| NumPy | 2.0.2 |
| SciPy | 1.13.1 |
| scikit-learn | 1.6.1 |
| statsmodels | 0.15.0 |
| pandas | 2.3.3 |
| matplotlib | 3.9.4 |
| seaborn | 0.13.2 |
| PyTorch | 2.5.1 (CPU) |

Tests whose reference package is missing are reported as such, not as failures.
