Every metric SpinoML computes, with its formula, its range, the direction that is better, and the library function it matches. `listMetrics()` gives the same list in code.

```ts
import { listMetrics } from "spinoml";

const metrics = listMetrics("binary");
console.log(metrics.map((metric) => metric.label));
```

{{metrics}}
