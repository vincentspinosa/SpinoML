const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("training", {
  start: () => ipcRenderer.invoke("train"),
  cancel: () => ipcRenderer.invoke("cancel"),
  onProgress: (listener) => ipcRenderer.on("progress", (_event, progress) => listener(progress)),
});
