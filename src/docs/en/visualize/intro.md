**Visualize Data** draws charts of your datasets and of your models' results, and exports them for publication.

## Sources {#sources}

A dashboard is attached to a dataset; each chart on it has its own source:

- a **dataset** of the session (any version), for data charts; **Upload CSV** adds one directly (scanned as on the Import page) and shows its dashboard;
- a **model trained in this session**, for model charts (residuals, confusion matrix, ROC curve, importances…);
- **model outputs**: sent from Predict with *Visualize these predictions*, or uploaded from a file with **Upload Model Outputs (JSON)** (a training's *Outputs (JSON)*, or a prediction's *Model Outputs (JSON)*). Charts that read the fitted model itself (coefficients, importances, loss curve…) ask for the training's model too, from this session or a model file.

## Options, facets and annotations {#options}

Each chart has its columns, an optional *group by* column, and the options of its kind (bins, smoothing, scales…). A **facet** column draws one panel per group. The options you used last for a chart kind are remembered; **Reset to default**, above the options, goes back to SpinoML's. The configuration panel sits on the left; **Display Plot** draws the chart. Tick **Redraw after each change** to redraw as you edit (charts on very large data, and charts that refit the model, still wait for Display Plot).

## Exports {#exports}

**SVG**, **PNG** (at 150, 300 or 600 dpi) and **PDF**, at a chosen size in millimetres and font size, plus the drawn values as CSV. Each image carries the chart's document inside it, so **Upload Image** opens an exported image again as an editable chart; an image that SpinoML did not export is refused. **Download all plots** gives every plot in the format you choose, as one ZIP or one by one.

SpinoML keeps nothing after you close the tab: download the plots you want to keep. Without data in the session, the plot types are still listed; load a dataset, train a model, or upload model outputs, to create one.

## Chart types {#charts}

{{chart-list}}
