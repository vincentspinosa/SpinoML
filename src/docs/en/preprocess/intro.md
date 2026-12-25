Preprocessing turns an imported dataset into the data a model can learn from. In SpinoML it is a **script**: an ordered list of steps that you build in the **Script Builder** (Data → Preprocessing), run on the dataset, save, download and run again on other files.

## The Script Builder {#script-builder}

The categories of actions (*Delete ID column*, *Feature selection*, *Row selection*, *One-hot encoding*, *Normalization*, *Scaling*, *Handle missing values*, *Handle outliers*, and more) are shown as a grid: a category with one action adds it at once, one with several opens the list of its actions. Once the script has steps, **Add action**, under the last step, shows the grid there. Each step is a panel; the last one added is open, the others show their name and datasets, and open or close with a click. Adding a step opens its editor: its columns, its parameters with their defaults, and a link to its page in this documentation. Each step is checked against the columns it will receive, so a problem (a column removed by an earlier step, a text column given to a numeric step) is shown before anything runs.

- **Reorder** steps with the arrow buttons (the first step has only ↓, the last only ↑); **Undo** and **Redo** (also Ctrl/Cmd+Z and Ctrl/Cmd+Shift+Z) cover every change.
- **Run Script** runs the script on the dataset; the result becomes a new version of the dataset in the session.
- **Also offer this step's dataset for download at the end** marks a step whose result you also want as a file: when the script has run, it is offered for download together with the script's result.

## Several datasets {#datasets-used}

**Dataset(s) used** lists the datasets of the script, A first (the dataset the result is saved to), then B, C… added with **Add dataset**. **Show info** lists everything known about a dataset; **Remove Dataset** takes it out of the script.

- With several datasets, each step has a **Dataset** select: the step works on that dataset. The dataset chosen for a step becomes the default for the next ones.
- A step that combines datasets (join, append rows, side by side, nearest-key join, fill from another dataset) has two selects: it writes into the first dataset and uses up the second.
- Before the split, and at the end of the script, a single table must remain. Otherwise **Run Script** stays disabled and the message names the datasets still to combine.
- **Duplicate step** (⧉) copies a step for the next dataset, until every dataset has it.

## The download section, and why the split comes first {#download-section}

The **Download section** says what the script produces: the full dataset, or *Train – test*, *Train – validation* or *Train – validation – test* parts, with their percentages, an optional *Stratify by* column and a seed.

The split is made **before** any step that learns from the data (scaling, imputation, encoding, outlier limits…). Those steps learn from the training part only and are then applied, unchanged, to the other parts. Learning them on all the rows would let information from the validation and test rows leak into the model and make its scores optimistic. When a script contains such a step before its own split, the builder offers to move it.

## Saving, downloading and reusing a script {#save}

- **Download Script**, next to *Run Script*, writes it as a JSON file, with its download section. Download any script you might reuse, even partly: no need to build the same thing twice.
- After a run, **Download the new Dataset** downloads the full dataset; with a split, **Download the N new Datasets** downloads every part, as one ZIP file or one file at a time, as you choose.
- When a step is marked *Also offer this step's dataset for download at the end*, the download section asks how its dataset is downloaded: **Same as Final Dataset** (split into the same parts, the default) or **Full Dataset** (one file). With *Full dataset* as the final download, both give the same thing, so the choice is greyed out. Those datasets are counted in *N*.
- **Upload Script (JSON)** opens a downloaded script. Its columns are matched by name with the current dataset; the steps whose columns are missing are marked.
- The script you ran last is the one the page starts from next time; **Reset to default**, at the top of the page, empties it.

## The steps {#steps}

Each step has its own page: what it computes, its parameters (default, range, when it applies), and the library function it matches.

{{op-categories}}
