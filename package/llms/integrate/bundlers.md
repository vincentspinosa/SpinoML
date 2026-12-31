# Bundlers

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Bundlers

A bundler puts your code and its packages in a few files. SpinoML works with esbuild, Rollup, webpack and Next.js without any setting: the engine, the program of the worker threads and the tutorial data are held in the package's JavaScript, so no file is left behind.

Two settings of the bundler matter:

- The target is Node.js, not the browser.
- The output can be ES modules or CommonJS. With ES modules, keep them split in several files when the bundler offers it: the charts are then loaded only when they are used.

#### esbuild

```bash
npx esbuild server.js --bundle --platform=node --format=esm --splitting --outdir=dist
```

#### webpack

Set `target: "node"`.

#### Rollup

Add the plugins `@rollup/plugin-node-resolve`, `@rollup/plugin-commonjs` and `@rollup/plugin-json`.

Vite and tools built on it bundle the interface. Keep SpinoML in the server part, where packages are usually left outside the bundle.

### Leaving SpinoML outside the bundle

This is often the simplest: the bundler leaves `import "spinoml"` as it is, and the package is installed on the server. With esbuild: `--external:spinoml`. With Next.js: `serverExternalPackages: ["spinoml"]` in `next.config.js`.

### Giving the paths yourself

An unusual setup can read the engine and the worker program from files, for example when a security rule forbids code that is not in a file. Copy `dist/engine/spinoml-engine.wasm` and `dist/runtime/worker-host.cjs` from the package, and give their paths before the first computation:

```ts
import { SpinoML } from "spinoml";

SpinoML.configure({
  enginePath: "/app/assets/spinoml-engine.wasm",
  workerPath: "/app/assets/worker-host.cjs",
});
```

Both files must come from the same version of the package as your code. If a path is wrong, SpinoML throws an `EngineError` that names it. Without these options, the package uses its own copies: remove them if you do not need them.

### Optional packages

PNG and PDF charts use `@resvg/resvg-js`, which holds a native file for each operating system. Leave it outside the bundle: `--external:@resvg/resvg-js`. SVG charts do not need it.
