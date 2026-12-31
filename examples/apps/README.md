# Example applications

Small complete applications that use the `spinoml` package from npm. Copy a folder, run `npm install`, then its commands.

| Folder | What it shows | Commands |
|---|---|---|
| `http-server` | A prediction API with `node:http`: rows in JSON, checked with the model's JSON Schema | `npm run train`, then `npm start` |
| `nextjs` | A Next.js route that predicts, and a page that draws a chart computed on the server | `npm run build`, then `npm start` |
| `electron` | A desktop window with a training in progress | `npm start` |
| `background-job` | A task that trains, saves the model and its report, and exits | `npm start` |
| `commonjs` | The package with `require()` | `npm start` |

In the repository, `npm run test:apps` runs each of them with the package built from the sources.
