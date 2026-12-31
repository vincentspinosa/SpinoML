# Next.js

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Next.js

SpinoML runs in the server part of a Next.js application: route handlers, server components and server actions. There is nothing to configure. The whole example is in [examples/apps/nextjs](https://github.com/vincentspinosa/SpinoML/tree/main/examples/apps/nextjs).

### The model, loaded once

`app/model.js` keeps the model between two requests:

```js
import { Model } from "spinoml";

let loading = null;

export function getModel() {
  loading ??= Model.load("model.json");
  return loading;
}
```

### A route that predicts

`app/api/predict/route.js`:

```js
import { SpinoMLError } from "spinoml";
import { getModel } from "../../model.js";

export const runtime = "nodejs";

export async function POST(request) {
  const rows = await request.json().catch(() => null);
  if (!rows) return Response.json({ error: "Send the rows in JSON." }, { status: 400 });
  try {
    const model = await getModel();
    const output = await model.predict(rows, { metrics: false });
    return Response.json({ predictions: output.predictions, probabilities: output.proba });
  } catch (error) {
    if (error instanceof SpinoMLError) return Response.json({ error: error.message }, { status: 400 });
    throw error;
  }
}
```

> [!WARNING]
> SpinoML needs the Node.js runtime: `export const runtime = "nodejs"`. It does not run on the Edge runtime, which has no worker threads.

### A page with a chart

A server component computes the chart, and sends its ECharts option to a client component that draws it (`npm install echarts`).

`app/page.jsx`:

```js
import { Chart, Dataset } from "spinoml";
import { ChartView } from "./chart-view.jsx";

export const dynamic = "force-dynamic";

export default async function Page() {
  const dataset = await Dataset.load("customers.csv");
  const chart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
  return <ChartView option={chart.toJSON().option} />;
}
```

`app/chart-view.jsx`:

```js
"use client";
import { useEffect, useRef } from "react";
import * as echarts from "echarts";

export function ChartView({ option }) {
  const element = useRef(null);
  useEffect(() => {
    const chart = echarts.init(element.current);
    chart.setOption(option);
    return () => chart.dispose();
  }, [option]);
  return <div ref={element} style={{ width: 640, height: 480 }} />;
}
```

Never import `spinoml` in a file that starts with `"use client"`: it does not run in the browser.

### Trainings

A training can last longer than a request is allowed to. On your own server, start it and let the page ask for its progress: see [Background jobs](llms/integrate/background-jobs.md). On a platform that stops the server between requests, run it in a separate job.
