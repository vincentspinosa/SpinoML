/**
 * Error model (SDK Implementation §20). Every error the SDK throws is a `SpinoMLError` subclass
 * with a stable `code`, a message in the No-Code wording where one exists, and `details`. Errors are
 * ordinary thrown errors (rejected promises): the SDK never exits the process.
 */

export class SpinoMLError extends Error {
  readonly code: string;
  readonly details: Readonly<Record<string, unknown>>;
  constructor(code: string, message: string, details: Record<string, unknown> = {}, options?: { cause?: unknown }) {
    super(message, options);
    this.name = new.target.name;
    this.code = code;
    this.details = details;
  }
}

/** A file is missing, unreadable or unwritable (`details.errno`: the Node error code, such as ENOENT). */
export class FileError extends SpinoMLError {
  constructor(message: string, details: { path: string; errno?: string } & Record<string, unknown>, options?: { cause?: unknown }) {
    super("FILE", message, details, options);
  }
}
/** The file's encoding is unsupported or its bytes cannot be decoded. */
export class EncodingError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("ENCODING", message, details);
  }
}
/** The CSV is malformed. */
export class CsvError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("CSV", message, details);
  }
}
/** The dataset's import failed: fix it first (`fixData`). */
export class DatasetNeedsFixingError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("DATASET_NEEDS_FIXING", message, details);
  }
}
/** An option or parameter is unknown, of the wrong type, out of range, or does not apply. */
export class OptionError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("OPTION", message, details);
  }
}
/** A column does not exist (`details.suggestions`: the closest names). */
export class ColumnNotFoundError extends SpinoMLError {
  constructor(message: string, details: { column: string | number; suggestions?: string[] } & Record<string, unknown>) {
    super("COLUMN_NOT_FOUND", message, details);
  }
}
/** A column type is invalid, or a type change fails on some rows (`details.failing_rows`). */
export class ColumnTypeError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("COLUMN_TYPE", message, details);
  }
}
/** A model file is invalid or incomplete. */
export class ModelFormatError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("MODEL_FORMAT", message, details);
  }
}
/** A file's format, kind or major version is unknown (model, script, checkpoint, chart). */
export class UnsupportedFormatError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("UNSUPPORTED_FORMAT", message, details);
  }
}
/** The operation does not exist for this object (predict with DBSCAN, pause a model that cannot pause, …). */
export class UnsupportedOperationError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("UNSUPPORTED_OPERATION", message, details);
  }
}
/** The model's features and the dataset's columns do not match. */
export class SchemaMismatchError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("SCHEMA_MISMATCH", message, details);
  }
}
/** A model's kept preprocessing cannot be applied to these rows. */
export class PreprocessingStateError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("PREPROCESSING_STATE", message, details);
  }
}
/** The rows asked for are invalid. */
export class RowSelectionError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("ROW_SELECTION", message, details);
  }
}
/** A DataScript problem: `ScriptFormatError` (the file), `ScriptValidationError` (a step), `ScriptInputError` (the inputs). */
export class ScriptError extends SpinoMLError {
  constructor(code: string, message: string, details: Record<string, unknown> = {}) {
    super(code, message, details);
  }
}
export class ScriptFormatError extends ScriptError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("SCRIPT_FORMAT", message, details);
  }
}
export class ScriptValidationError extends ScriptError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("SCRIPT_VALIDATION", message, details);
  }
}
export class ScriptInputError extends ScriptError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("SCRIPT_INPUT", message, details);
  }
}
/** Invalid split percentages or stratify column. */
export class SplitError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("SPLIT", message, details);
  }
}
/** The fixed table still cannot be imported (`report`: reasons, notes, steps applied). Nothing was written. */
export class FixFailedError extends SpinoMLError {
  readonly report: Readonly<Record<string, unknown>>;
  constructor(message: string, report: Record<string, unknown>) {
    super("FIX_FAILED", message, { report });
    this.report = report;
  }
}
/** A cell index is out of range. */
export class CellIndexError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("CELL_INDEX", message, details);
  }
}
/** An output path equals an input file, or two outputs would be the same file. */
export class OutputCollisionError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("OUTPUT_COLLISION", message, details);
  }
}
/** The source file changed since it was loaded. */
export class StaleDatasetError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("STALE_DATASET", message, details);
  }
}
/** A checkpoint belongs to another training (its training key differs). */
export class CheckpointMismatchError extends SpinoMLError {
  constructor(message: string, details: Record<string, unknown> = {}) {
    super("CHECKPOINT_MISMATCH", message, details);
  }
}
/** The run was cancelled. */
export class CancelledError extends SpinoMLError {
  constructor(message = "Cancelled.", details: Record<string, unknown> = {}) {
    super("CANCELLED", message, details);
  }
}
/** The computation engine could not load, or failed while running (`details.causes`). */
export class EngineError extends SpinoMLError {
  constructor(message: string, details: { causes?: string[] } & Record<string, unknown> = {}, options?: { cause?: unknown }) {
    super("ENGINE", message, details, options);
  }
}
/** PNG or PDF export needs an optional package that is not installed. */
export class OptionalDependencyError extends SpinoMLError {
  constructor(message: string, details: { package: string } & Record<string, unknown>) {
    super("OPTIONAL_DEPENDENCY", message, details);
  }
}

/** The shared core's cancellation (`src/core/progress` CancelledError, by name across threads). */
export function isCancellation(err: unknown): boolean {
  return !!err && typeof err === "object" && (err as { name?: unknown }).name === "CancelledError";
}
