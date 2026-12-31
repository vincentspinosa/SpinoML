# Electron

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Electron

In a desktop application, everything runs on the user's computer: the data never leaves it, and it works offline. SpinoML runs in the main process, and the window receives plain JSON. The whole example is in [examples/apps/electron](https://github.com/vincentspinosa/SpinoML/tree/main/examples/apps/electron).

### The main process

```js
import path from "node:path";
import { app, BrowserWindow, ipcMain } from "electron";
import { Dataset, MLP } from "spinoml";

let current = null;

ipcMain.handle("train", async (event) => {
  const dataset = await Dataset.tutorial();
  current = new MLP({ hiddenLayers: [16], epochs: 100 }).train("diagnosis", dataset, { features: { exclude: ["id"] } });
  for await (const progress of current) event.sender.send("progress", progress);
  const result = await current;
  return { accuracy: result.summary.test.accuracy.mean };
});
ipcMain.handle("cancel", () => current?.cancel());

app.whenReady().then(() => {
  const window = new BrowserWindow({ webPreferences: { preload: path.join(import.meta.dirname, "preload.cjs") } });
  window.loadFile("index.html");
});
```

The training runs on a worker thread: the window stays responsive.

### Between the two

`preload.cjs` gives the window three functions, and nothing else:

```js
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("training", {
  start: () => ipcRenderer.invoke("train"),
  cancel: () => ipcRenderer.invoke("cancel"),
  onProgress: (listener) => ipcRenderer.on("progress", (_event, progress) => listener(progress)),
});
```

### The window

```js
const bar = document.getElementById("bar");

window.training.onProgress(({ done, total }) => {
  bar.value = total ? done / total : 0;
});
document.getElementById("train").addEventListener("click", async () => {
  const result = await window.training.start();
  document.getElementById("status").textContent = `Accuracy: ${(100 * result.accuracy).toFixed(1)}%`;
});
document.getElementById("cancel").addEventListener("click", () => window.training.cancel());
```

### Good to know

- Send JSON to the window, not SpinoML's objects: `result.toJSON()`, `output.toJSON()`, `chart.toJSON()`.
- Files the user chooses come from `dialog.showOpenDialog`: give the path to `Dataset.load`.
- Saved models go in `app.getPath("userData")`.
- PNG and PDF charts need optional packages, one of which has a file per operating system. SVG charts need nothing.
