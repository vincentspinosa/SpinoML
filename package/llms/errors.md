# Errors

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

Every error the package throws is a `SpinoMLError` subclass (the classes below), with a stable **code**, a **message** and **details**. Errors are ordinary thrown errors (rejected promises): the package never exits the process.

Test an error with `instanceof` (the class) or its **code**, not its message.

Every error has **code** (`string`), **message** (`string`), **details** (an object: its fields are below) and **cause** (the original error, when there is one).

```ts
import { SpinoMLError, OptionError } from "spinoml";
import { LogisticRegression } from "spinoml/models";

try {
  new LogisticRegression({ C: -1 });
} catch (modelError) {
  if (modelError instanceof OptionError) console.log(modelError.message);
  else if (modelError instanceof SpinoMLError) console.log(modelError.code);
  else throw modelError;
}
```

## FileError

Thrown when: a file is missing, unreadable or unwritable. Its **code** is `"FILE"`.

**details**:
- **path** (`string`): The file.
- **errno** (`string | undefined`): The code of Node.js, such as `ENOENT` (the file does not exist).

## EncodingError

Thrown when: the file's encoding is unsupported or its bytes cannot be decoded. Its **code** is `"ENCODING"`.

**details**:
- **reasons** (`string[]`): What went wrong.
- **file** (`string`): The file.

## CsvError

Thrown when: the CSV is malformed. Its **code** is `"CSV"`.

**details**:
- **reasons** (`string[]`): What went wrong.
- **file** (`string`): The file.

## DatasetNeedsFixingError

Thrown when: the dataset's import failed: fix it first with `fixData`. Its **code** is `"DATASET_NEEDS_FIXING"`.

**details**:
- **dataset** (`string`): The dataset.
- **stage** (`string`): Where the reading stopped: `decode` or `commit`.
- **reasons** (`string[]`): Why.

## OptionError

Thrown when: an option or parameter is unknown, of the wrong type, out of range, or does not apply. Its **code** is `"OPTION"`.

**details**:
- **option** (`string | undefined`): The option that is wrong.
- **unknown** (`string[] | undefined`): The names that do not exist.
- **known** (`string[] | undefined`): The names that exist.
- **suggestions** (`string[] | undefined`): The closest names.
- **blockers** (`object[] | undefined`): For a training: what stops it, as in **blockers** of **preflight**.

## ColumnNotFoundError

Thrown when: a column does not exist. Its **code** is `"COLUMN_NOT_FOUND"`.

**details**:
- **column** (`string | number`): The column asked for.
- **suggestions** (`string[] | undefined`): The closest names.

## ColumnTypeError

Thrown when: a column type is invalid, or a type change fails on some rows. Its **code** is `"COLUMN_TYPE"`.

**details**:
- **column** (`string | undefined`): The column.
- **failingRows** (`number[] | undefined`): The rows that can't be converted, from 0.
- **reasons** (`string[] | undefined`): Every problem.

## ModelFormatError

Thrown when: a model file is invalid or incomplete. Its **code** is `"MODEL_FORMAT"`.

## UnsupportedFormatError

Thrown when: a file's format, kind or major version is unknown (model, script, checkpoint, chart): a newer file needs a newer version of the package. Its **code** is `"UNSUPPORTED_FORMAT"`.

**details**:
- **path** (`string | undefined`): The file.
- **formats** (`string[] | undefined`): The formats expected.

## UnsupportedOperationError

Thrown when: the operation does not exist for this object (pausing a model that cannot pause…). Its **code** is `"UNSUPPORTED_OPERATION"`.

**details**:
- **kind** (`string | undefined`): For a chart: its name.
- **source** (`string | undefined`): For a chart: what it was drawn from.
- **option** (`string | undefined`): The option that does not apply.

## SchemaMismatchError

Thrown when: the model's features and the data's columns do not match: a column is missing, or its type, its unit or the way it was read is not that of the training. Its **code** is `"SCHEMA_MISMATCH"`.

**details**:
- **model** (`string`): The model.
- **errors** (`string[] | undefined`): Every problem.
- **column** (`string | undefined`): The column.
- **row** (`number | undefined`): The row, from 0.
- **type** (`string | undefined`): The type expected.

## PreprocessingStateError

Thrown when: a step of the preparation cannot run on these rows, in a training or in a prediction: for example, a category never seen in training. Also when new rows, or validation data, were prepared apart, with values of their own, or look already prepared. Its **code** is `"PREPROCESSING_STATE"`.

**details**:
- **causes** (`string[] | undefined`): The messages of the steps.
- **operations** (`string[] | undefined`): The steps that the rows went through.
- **columns** (`string[] | undefined`): The columns that look already prepared.
- **option** (`string | undefined`): The option that says it: **dataState**.
- **model** (`string | undefined`): The model.

## RowSelectionError

Thrown when: the rows asked for are invalid. Its **code** is `"ROW_SELECTION"`.

**details**:
- **nRows** (`number | undefined`): The number of rows.
- **row** (`number | undefined`): The row that does not exist.
- **selection** (`RowSelection`): What was asked.

## ScriptError

Thrown when: a DataScript problem; it is the parent of ScriptFormatError, ScriptValidationError and ScriptInputError. Its **code** is that of the class below it.

## ScriptFormatError

Thrown when: a script file is invalid. It extends `ScriptError`. Its **code** is `"SCRIPT_FORMAT"`.

## ScriptValidationError

Thrown when: a step of a script is invalid on these data. It extends `ScriptError`. Its **code** is `"SCRIPT_VALIDATION"`.

**details**:
- **steps** (`object[]`): The steps with errors, as in **steps** of **validate**.
- **unmatchedColumns** (`string[]`): The columns that the data do not have.

## ScriptInputError

Thrown when: a script's inputs are wrong (datasets not combined, unknown letters). It extends `ScriptError`. Its **code** is `"SCRIPT_INPUT"`.

**details**:
- **inputErrors** (`string[]`): Every problem.
- **letters** (`string[] | undefined`): The letters of the datasets.

## SplitError

Thrown when: the split percentages or the stratify column are invalid. Its **code** is `"SPLIT"`.

**details**:
- **outputErrors** (`string[] | undefined`): Every problem.
- **problems** (`string[] | undefined`): Every problem of **output**.

## FixFailedError

Thrown when: the fixed table still cannot be imported. Nothing was written. Its **code** is `"FIX_FAILED"`.

**report**:
- **reasons** (`string[]`): Why the table still can't be read.
- **problemsFound** (`FixProblem[]`): The errors found.
- **stepsApplied** (`FixStep[]`): The steps that ran.
- **notes** (`object[]`): What was changed.

## OutputCollisionError

Thrown when: an output path equals an input file, or two outputs would be the same file. Its **code** is `"OUTPUT_COLLISION"`.

**details**:
- **paths** (`string[] | undefined`): The paths that are the same.
- **input** (`string | undefined`): The file read.
- **output** (`string | undefined`): The file to write.

## CheckpointMismatchError

Thrown when: a checkpoint belongs to another training. Its **code** is `"CHECKPOINT_MISMATCH"`.

**details**:
- **checkpointKey** (`string`): The training of the checkpoint.
- **trainingKey** (`string`): This training.

## CancelledError

Thrown when: the run was cancelled (**cancel**, or `SpinoML.close`). Its **code** is `"CANCELLED"`.

## EngineError

Thrown when: the computation engine could not load, or failed while running. Its **code** is `"ENGINE"`.

**details**:
- **causes** (`string[] | undefined`): The engine's messages.

## MemoryLimitError

Thrown when: a dataset, or a work on it (a training, a script, a repair, an export…), needs more memory than SpinoML may use, or a model is too large to be saved. Your program keeps running: catch this error to answer with your own message. Its **code** is `"MEMORY_LIMIT"`.

**details**:
- **dataset** (`string | undefined`): The name of the dataset (not given for a model that is too large to be saved).
- **requiredBytes** (`number`): The memory that is needed: about, or at least for a computation that stopped on the way.
- **availableBytes** (`number`): The memory that SpinoML may use: the limit of Node.js, or half of the memory of the computer if it is more.

## OptionalDependencyError

Thrown when: a PNG or PDF export needs an optional package that is not installed: `@resvg/resvg-js` for PNG, `@resvg/resvg-js` and `jpeg-js` for PDF. Its **code** is `"OPTIONAL_DEPENDENCY"`.

**details**:
- **package** (`string`): The package to install.

## isCancellation

true for a `CancelledError`, and for the engine's own cancellation errors coming back from a worker thread: use it to tell a cancelled run from a failed one.

Signature:
```ts
function isCancellation(err: unknown): boolean;
```

Parameters:
- **err** (`unknown`; required): The error caught.

Returns:
- **result** (`boolean`): true when the error is a cancellation.

Example:
```ts
import { isCancellation } from "spinoml";
import { RandomForestClassifier } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const trainingRun = new RandomForestClassifier().train("churned", "customers.csv", { features });
await trainingRun.cancel();
try {
  await trainingRun;
} catch (trainingError) {
  console.log(isCancellation(trainingError));
}
```
