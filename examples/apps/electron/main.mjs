// A desktop application: the training runs in the main process, its progress shows in the window.
import path from "node:path";
import { app, BrowserWindow, ipcMain } from "electron";
import { Dataset, MLP } from "spinoml";

let current = null;

ipcMain.handle("train", async (event) => {
  const dataset = await Dataset.tutorial();
  current = new MLP({ hiddenLayers: [16], epochs: 100 }).train("diagnosis", dataset, {
    features: { exclude: ["id"] },
  });
  for await (const progress of current) event.sender.send("progress", progress);
  const result = await current;
  return { accuracy: result.summary.test.accuracy.mean, nTrainRows: result.nTrainRows };
});
ipcMain.handle("cancel", () => current?.cancel());

app.whenReady().then(() => {
  const window = new BrowserWindow({ width: 520, height: 260, webPreferences: { preload: path.join(import.meta.dirname, "preload.cjs") } });
  window.loadFile("index.html");
});
app.on("window-all-closed", () => app.quit());

// For `npm run test:apps`: press the button, print what the window shows, and quit.
if (process.env.SPINOML_TEST) {
  app.on("web-contents-created", (_event, contents) => {
    contents.once("did-finish-load", async () => {
      const shown = await contents.executeJavaScript(`new Promise((resolve) => {
        const status = document.getElementById("status");
        const updates = [];
        new MutationObserver(() => {
          updates.push(status.textContent);
          if (/^(Done|Stopped)/.test(status.textContent)) resolve({ last: status.textContent, updates: updates.length });
        }).observe(status, { childList: true });
        document.getElementById("train").click();
      })`);
      console.log(JSON.stringify(shown));
      app.quit();
    });
  });
}
