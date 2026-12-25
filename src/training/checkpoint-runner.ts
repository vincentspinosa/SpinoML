/**
 * Automatic checkpoint downloads — native .spinoml + proven Linear/Ridge foreign.
 * Failed downloads are listed. When stopAfterDownload is off and a download is
 * blocked/fails, training continues.
 */

import type { EngineExports } from "../engine/types";
import {
  buildLinearForeignPayload,
  foreignPayloadToJson,
  isForeignExportOffered,
} from "../export/foreign";
import { predictFromBundle } from "./session";
import { sessionToSpinoml, spinomlToText } from "./session";
import type { SessionResult } from "./session";
import {
  type CheckpointFormatId,
  type CheckpointScheduleConfig,
  offeredCheckpointFormats,
  shouldCheckpointAtStep,
} from "./checkpoint-schedule";

/** Browser download of a checkpoint file (this older automatic-download design runs in the browser only). */
export interface DownloadAttemptResult {
  ok: boolean;
  reason?: string;
}

/** Browser download helper. Returns ok=false when the attempt throws (blocked/unavailable). */
export type DownloadFn = (
  filename: string,
  text: string,
) => DownloadAttemptResult;

export function downloadTextFile(
  filename: string,
  text: string,
): DownloadAttemptResult {
  try {
    const blob = new Blob([text], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.rel = "noopener";
    a.click();
    URL.revokeObjectURL(url);
    return { ok: true };
  } catch (e) {
    return {
      ok: false,
      reason: e instanceof Error ? e.message : String(e),
    };
  }
}

export interface CheckpointFailure {
  step: number;
  format: CheckpointFormatId | "foreign_payload";
  filename: string;
  reason: string;
}

export interface CheckpointRunState {
  bestMetric: number | null;
  failures: CheckpointFailure[];
  downloadsSucceeded: number;
  lastPauseRequested: boolean;
  log: string[];
}

export function createCheckpointRunState(): CheckpointRunState {
  return {
    bestMetric: null,
    failures: [],
    downloadsSucceeded: 0,
    lastPauseRequested: false,
    log: [],
  };
}

export interface CheckpointStepContext {
  step: number;
  metric?: number;
  improveDirection?: "lower" | "higher";
  /** Finished fit / last epoch — see schedule `terminal`. */
  terminal?: boolean;
  result: SessionResult;
  exports: EngineExports;
  config: CheckpointScheduleConfig;
  run: CheckpointRunState;
  /** Injectable for tests / browser-block simulation. */
  downloadFn?: DownloadFn;
}

export interface CheckpointStepOutcome {
  attempted: boolean;
  downloaded: boolean;
  /** True when stopAfterDownload is on and at least one download succeeded. */
  pauseForReview: boolean;
  failuresThisStep: CheckpointFailure[];
}

/**
 * Evaluate schedule at `step` and attempt configured downloads.
 * Never throws for a blocked download when stopAfterDownload is off —
 * failures are appended to `run.failures` and training may continue.
 */
export async function runCheckpointStep(
  ctx: CheckpointStepContext,
): Promise<CheckpointStepOutcome> {
  const decisionInput: Parameters<typeof shouldCheckpointAtStep>[0] = {
    step: ctx.step,
    bestMetric: ctx.run.bestMetric,
    improveDirection: ctx.improveDirection ?? "lower",
    terminal: ctx.terminal === true,
    config: ctx.config,
  };
  if (ctx.metric != null) decisionInput.metric = ctx.metric;
  const decision = shouldCheckpointAtStep(decisionInput);
  ctx.run.bestMetric = decision.nextBestMetric;

  if (!decision.shouldDownload) {
    return {
      attempted: false,
      downloaded: false,
      pauseForReview: false,
      failuresThisStep: [],
    };
  }

  const offered = new Set(offeredCheckpointFormats(ctx.result.algorithmId));
  const selected = ctx.config.formats.filter((f) => offered.has(f));
  const failuresThisStep: CheckpointFailure[] = [];
  let anyOk = false;
  const download = ctx.downloadFn ?? defaultDownload;

  const wantNative = selected.includes("native_spinoml");
  const foreignSelected = selected.filter(
    (f): f is "onnx" | "skops" | "joblib" =>
      f === "onnx" || f === "skops" || f === "joblib",
  );

  let file;
  try {
    file = await sessionToSpinoml(ctx.result);
  } catch (e) {
    const reason = e instanceof Error ? e.message : String(e);
    const fail: CheckpointFailure = {
      step: ctx.step,
      format: "native_spinoml",
      filename: `${ctx.result.algorithmId}.step${ctx.step}.spinoml`,
      reason: `bundle build failed: ${reason}`,
    };
    failuresThisStep.push(fail);
    ctx.run.failures.push(fail);
    ctx.run.log.push(
      `step ${ctx.step}: checkpoint aborted — ${fail.reason}`,
    );
    return {
      attempted: true,
      downloaded: false,
      pauseForReview: false,
      failuresThisStep,
    };
  }

  if (wantNative) {
    const filename = `${ctx.result.algorithmId}.step${ctx.step}.spinoml`;
    try {
      const text = await spinomlToText(file);
      const res = download(filename, text);
      if (res.ok) {
        anyOk = true;
        ctx.run.downloadsSucceeded++;
        ctx.run.log.push(`step ${ctx.step}: downloaded ${filename}`);
      } else {
        const fail: CheckpointFailure = {
          step: ctx.step,
          format: "native_spinoml",
          filename,
          reason: res.reason ?? "download blocked or failed",
        };
        failuresThisStep.push(fail);
        ctx.run.failures.push(fail);
        ctx.run.log.push(`step ${ctx.step}: FAILED ${filename} — ${fail.reason}`);
      }
    } catch (e) {
      const fail: CheckpointFailure = {
        step: ctx.step,
        format: "native_spinoml",
        filename,
        reason: e instanceof Error ? e.message : String(e),
      };
      failuresThisStep.push(fail);
      ctx.run.failures.push(fail);
      ctx.run.log.push(`step ${ctx.step}: FAILED ${filename} — ${fail.reason}`);
    }
  }

  if (foreignSelected.length > 0) {
    const allowed = foreignSelected.filter((f) =>
      isForeignExportOffered(ctx.result.algorithmId, f),
    );
    const refused = foreignSelected.filter(
      (f) => !isForeignExportOffered(ctx.result.algorithmId, f),
    );
    for (const f of refused) {
      const fail: CheckpointFailure = {
        step: ctx.step,
        format: f,
        filename: `${ctx.result.algorithmId}.step${ctx.step}.foreign-payload.json`,
        reason: `foreign format ${f} not offered for ${ctx.result.algorithmId}`,
      };
      failuresThisStep.push(fail);
      ctx.run.failures.push(fail);
    }
    if (allowed.length > 0) {
      const filename = `${ctx.result.algorithmId}.step${ctx.step}.foreign-payload.json`;
      try {
        const nFeat = file.featureNames.length;
        const parityX: number[] = [];
        for (let r = 0; r < 5; r++) {
          for (let c = 0; c < nFeat; c++) {
            parityX.push((r * nFeat + c) / 10);
          }
        }
        const referencePredictions = predictFromBundle(
          ctx.exports,
          file,
          parityX,
        );
        const payload = buildLinearForeignPayload(file, {
          parityX,
          referencePredictions,
        });
        const res = download(filename, foreignPayloadToJson(payload));
        if (res.ok) {
          anyOk = true;
          ctx.run.downloadsSucceeded++;
          ctx.run.log.push(
            `step ${ctx.step}: downloaded ${filename} (${allowed.join(",")})`,
          );
        } else {
          const fail: CheckpointFailure = {
            step: ctx.step,
            format: "foreign_payload",
            filename,
            reason: res.reason ?? "download blocked or failed",
          };
          failuresThisStep.push(fail);
          ctx.run.failures.push(fail);
          ctx.run.log.push(
            `step ${ctx.step}: FAILED ${filename} — ${fail.reason}`,
          );
        }
      } catch (e) {
        const fail: CheckpointFailure = {
          step: ctx.step,
          format: "foreign_payload",
          filename,
          reason: e instanceof Error ? e.message : String(e),
        };
        failuresThisStep.push(fail);
        ctx.run.failures.push(fail);
        ctx.run.log.push(
          `step ${ctx.step}: FAILED ${filename} — ${fail.reason}`,
        );
      }
    }
  }

  const pauseForReview = ctx.config.stopAfterDownload === true && anyOk;
  ctx.run.lastPauseRequested = pauseForReview;
  if (pauseForReview) {
    ctx.run.log.push(
      `step ${ctx.step}: pause for review (stop-after-download on)`,
    );
  } else if (failuresThisStep.length > 0 && !ctx.config.stopAfterDownload) {
    ctx.run.log.push(
      `step ${ctx.step}: download failure(s) listed; training continues`,
    );
  }

  return {
    attempted: true,
    downloaded: anyOk,
    pauseForReview,
    failuresThisStep,
  };
}

function defaultDownload(filename: string, text: string): DownloadAttemptResult {
  return downloadTextFile(filename, text);
}

export function formatCheckpointFailures(failures: CheckpointFailure[]): string {
  if (failures.length === 0) return "No failed checkpoint downloads.";
  return failures
    .map(
      (f) =>
        `step ${f.step} · ${f.format} · ${f.filename}: ${f.reason}`,
    )
    .join("\n");
}
