# Deploy

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Deploy

SpinoML needs one thing: Node.js 22.12 or later. There is no database, no Python, no GPU and no native build step.

### On a server

Any host that runs Node.js as a long-lived process fits: a virtual machine, a container, or a platform such as Railway, Render or Fly.io. Install the packages, and start your server.

Choose the machine for your trainings, not for your predictions:

- Cores: one training uses one core. More cores run more trainings at once.
- Memory: count the size of your data several times, for each training that runs at the same moment. See [Speed and memory](llms/integrate/performance.md).

To use a powerful machine for heavy trainings, run your training script on it: the code is the same as on your computer.

### Docker

```dockerfile
FROM node:22-slim
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY . .
CMD ["node", "server.mjs"]
```

- The number of workers follows the processors that Node.js sees, which can be those of the whole machine. If the container is limited to 2 processors, set it: `SpinoML.configure({ workers: 2 })`.
- When the container stops, close cleanly: on `SIGTERM`, stop accepting requests, then call `await SpinoML.close()`.

### Serverless platforms

Predictions work on a platform that runs functions with Node.js and worker threads. Check three things:

- The runtime is Node.js 22.12 or later. Edge runtimes do not fit.
- The memory holds the model. Start with 512 MB, and measure.
- The first request is slower: the engine and the model are loaded then. Load the model outside the handler, so the next requests reuse it, and set `SpinoML.configure({ workers: 1 })`.

Trainings do not fit there: functions are stopped after a time limit. Use a server or a background job.

### Models are data

Do not put a model that changes often in the image of your application: read it from [a database or object storage](llms/integrate/storage.md) when the server starts. You can then change the model without deploying the application again.

### Privacy

SpinoML makes no network request, so your users' data stays on your server. Your own obligations remain, for example what you tell your users about automated predictions.
