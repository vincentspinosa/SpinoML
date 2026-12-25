/**
 * The `spinoml` command (SDK Implementation, Step 12): the SDK's main functions from a terminal.
 *
 *   spinoml run <script.json> <data...> [-o output]
 *   spinoml fix <data> [-o output] [--drop-empty] [--steps fix.json] [--save-script fix.json]
 *   spinoml print <data> [--rows 20] [--start 0] [--step 1] [--include a,b] [--exclude c]
 *   spinoml profile <data> [--save profile.json]
 *   spinoml train <model_id> <target|-> <data> [--params p.json] [--features a,b | --exclude-features c] [--config c.json]
 *                 [--checkpoint-every N --checkpoint-dir DIR] [--resume cp.json] [-o model.json] [--no-signals]
 *   spinoml predict <model.json> <data> [--rows 0:50:2 | 1,5,-1] [--threshold t] [--data-state raw|preprocessed] [-o predictions.csv]
 *   spinoml chart <kind> <data> [--model model.json] [--columns a,b] [--group-by c] [--facet-by c] [--option k=v]… -o chart.svg
 *
 * Exit codes: 0 done, 1 error, 2 cancelled, 3 paused (the checkpoint and the resume command are printed).
 * Only `train` listens to Ctrl+C (and not with --no-signals): the first one pauses a pausable training
 * (otherwise cancels it), the second one stops it at once. The library itself never installs handlers.
 */
import fs from "node:fs";
import path from "node:path";
import { checkpointFileName } from "../../../../src/app-core/training";
import { serializeCheckpoint } from "../../../../src/engine/mlp-checkpoint";
import { Data, Dataset, fixData, printDataset, printProfile, saveProfile, type SplitDatasets } from "../data/index";
import { Chart } from "../charts/index";
import { Model, TrainingRun, type TrainingResult } from "../models/index";
import { isCancellation, SpinoMLError } from "../internal/errors";
import { ENGINE_ID, SDK_VERSION } from "../internal/version";
import { SpinoML } from "../runtime/spinoml";
import { writeAtomic } from "../runtime/fs";

export interface CliIO {
  stdout: { write(text: string): unknown };
  stderr: { write(text: string): unknown };
  /** Ctrl+C handling for `train` (default true; the --no-signals flag turns it off). */
  signals?: boolean;
  /** Where the current directory is (default process.cwd()). */
  cwd?: string;
}

export const EXIT = { ok: 0, error: 1, cancelled: 2, paused: 3 } as const;

class UsageError extends Error {}

const USAGE = `spinoml ${SDK_VERSION} — SpinoML for Node.js (engine ${ENGINE_ID})

Usage:
  spinoml run <script.json> <data...> [-o output]
  spinoml fix <data> [-o output] [--drop-empty] [--steps fix.json] [--save-script fix.json]
  spinoml print <data> [--rows 20] [--start 0] [--step 1] [--include a,b] [--exclude c]
  spinoml profile <data> [--save profile.json]
  spinoml train <model_id> <target|-> <data> [--params params.json] [--features a,b | --exclude-features c] [--config training_config.json]
                [--checkpoint-every N --checkpoint-dir DIR] [--resume checkpoint.json] [-o model.json] [--no-signals]
  spinoml predict <model.json> <data> [--rows 0:50:2 | 1,5,-1] [--threshold t] [--data-state raw|preprocessed] [-o predictions.csv]
  spinoml chart <kind> <data> [--model model.json] [--columns a,b] [--group-by c] [--facet-by c] [--option key=value]... -o chart.svg
  spinoml --version | --help

<data> is a CSV file. "-" as the target of train: no target (clustering, anomaly detection, PCA).
Exit codes: 0 done, 1 error, 2 cancelled, 3 paused.
`;

interface Parsed {
  positional: string[];
  options: Map<string, string[]>;
  flags: Set<string>;
}

/** `--name value`, `--name=value`, `-o value`, flags; the option names a command takes are given. */
function parse(args: readonly string[], valued: readonly string[], flags: readonly string[]): Parsed {
  const out: Parsed = { positional: [], options: new Map(), flags: new Set() };
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a === "--") {
      out.positional.push(...args.slice(i + 1));
      break;
    }
    if (a.startsWith("-") && a !== "-") {
      const eq = a.indexOf("=");
      const name = eq > 0 ? a.slice(0, eq) : a;
      if (flags.includes(name)) {
        if (eq > 0) throw new UsageError(`${name} takes no value.`);
        out.flags.add(name);
        continue;
      }
      if (!valued.includes(name)) throw new UsageError(`Unknown option ${name}${valued.length || flags.length ? ` (options: ${[...valued, ...flags].join(", ")})` : ""}.`);
      const value = eq > 0 ? a.slice(eq + 1) : args[++i];
      if (value === undefined) throw new UsageError(`${name} needs a value.`);
      out.options.set(name, [...(out.options.get(name) ?? []), value]);
      continue;
    }
    out.positional.push(a);
  }
  return out;
}

const one = (p: Parsed, name: string): string | undefined => {
  const v = p.options.get(name);
  if (v && v.length > 1) throw new UsageError(`${name} is given more than once.`);
  return v?.[0];
};
const int = (v: string | undefined, name: string): number | undefined => {
  if (v === undefined) return undefined;
  if (!/^-?\d+$/.test(v)) throw new UsageError(`${name} is a whole number (got "${v}").`);
  return Number(v);
};
const list = (v: string | undefined) => (v === undefined ? undefined : v.split(",").map((s) => s.trim()).filter(Boolean));
const json = (file: string, what: string): Record<string, unknown> => {
  let text: string;
  try {
    text = fs.readFileSync(file, "utf8");
  } catch (err) {
    throw new UsageError(`Cannot read ${what} ${file}: ${(err as Error).message}`);
  }
  try {
    const v = JSON.parse(text) as unknown;
    if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error("not a JSON object");
    return v as Record<string, unknown>;
  } catch (err) {
    throw new UsageError(`${what} ${file} is not a JSON object: ${(err as Error).message}`);
  }
};
function need(p: Parsed, n: number, usage: string): void {
  if (p.positional.length < n) throw new UsageError(`Missing argument. Usage: ${usage}`);
}
function noMore(p: Parsed, n: number, usage: string): void {
  if (p.positional.length > n) throw new UsageError(`Unexpected argument "${p.positional[n]}". Usage: ${usage}`);
}

/** `--rows`: "start:stop:step" (Python slice, parts may be empty) or "1,5,-1" (indexes). */
export function rowsOption(v: string | undefined): null | number[] | { start?: number; stop?: number; step?: number } {
  if (v === undefined) return null;
  const n = (s: string, what: string) => {
    if (!/^-?\d+$/.test(s.trim())) throw new UsageError(`--rows: ${what} "${s}" is not a whole number.`);
    return Number(s.trim());
  };
  if (v.includes(":")) {
    const parts = v.split(":");
    if (parts.length > 3) throw new UsageError('--rows: a range is "start:stop" or "start:stop:step".');
    const [a = "", b = "", c = ""] = parts;
    return { ...(a.trim() ? { start: n(a, "start") } : {}), ...(b.trim() ? { stop: n(b, "stop") } : {}), ...(c.trim() ? { step: n(c, "step") } : {}) };
  }
  return v.split(",").map((s) => n(s, "row"));
}

function describe(d: Dataset): string {
  return `${d.name}: ${d.n_rows} rows × ${d.n_cols} columns`;
}

async function cmdRun(p: Parsed, io: CliIO): Promise<number> {
  const usage = "spinoml run <script.json> <data...> [-o output]";
  need(p, 2, usage);
  const [script, ...data] = p.positional as [string, ...string[]];
  const out = one(p, "-o") ?? one(p, "--output") ?? null;
  const r = await Data.run(script, data.length === 1 ? data[0]! : data, out);
  const all = Array.isArray(r) ? r : [r];
  for (const x of all) {
    if (x instanceof Dataset) io.stdout.write(`${describe(x)}\n`);
    else for (const [k, v] of Object.entries(x as SplitDatasets)) if (v instanceof Dataset) io.stdout.write(`${k}: ${describe(v)}\n`);
  }
  if (out) io.stdout.write(`Written: ${out}\n`);
  return EXIT.ok;
}

async function cmdFix(p: Parsed, io: CliIO): Promise<number> {
  const usage = "spinoml fix <data> [-o output] [--drop-empty] [--steps fix.json] [--save-script fix.json]";
  need(p, 1, usage);
  noMore(p, 1, usage);
  const out = one(p, "-o") ?? one(p, "--output") ?? null;
  const steps = one(p, "--steps");
  const r = await fixData(p.positional[0]!, out, { ...(p.flags.has("--drop-empty") ? { drop_empty: true } : {}), ...(steps ? { steps } : {}) });
  io.stdout.write(r.problems_found.length ? `Problems found:\n${r.problems_found.map((x) => `  - ${x.text}`).join("\n")}\n` : "No problem found.\n");
  io.stdout.write(`Steps applied: ${r.steps_applied.length ? r.steps_applied.map((s) => s.op).join(", ") : "none"}\n`);
  if (r.notes.length) io.stdout.write(`Notes (${r.notes.length}):\n${r.notes.slice(0, 20).map((n) => `  - ${n.message}`).join("\n")}${r.notes.length > 20 ? "\n  …" : ""}\n`);
  io.stdout.write(`${describe(r.dataset)}\n`);
  if (r.output_file) io.stdout.write(`Written: ${r.output_file}\n`);
  const save = one(p, "--save-script");
  if (save) io.stdout.write(`Fix script: ${await r.saveFixScript(save)}\n`);
  return EXIT.ok;
}

async function cmdPrint(p: Parsed, io: CliIO): Promise<number> {
  const usage = "spinoml print <data> [--rows 20] [--start 0] [--step 1] [--include a,b] [--exclude c]";
  need(p, 1, usage);
  noMore(p, 1, usage);
  const d = await Dataset.load(p.positional[0]!);
  const rows = int(one(p, "--rows"), "--rows");
  const start = int(one(p, "--start"), "--start");
  const step = int(one(p, "--step"), "--step");
  const inc = list(one(p, "--include"));
  const exc = list(one(p, "--exclude"));
  printDataset(d, { ...(rows !== undefined ? { nb_rows_to_print: rows } : {}), ...(start !== undefined ? { start_with_row: start } : {}), ...(step !== undefined ? { step } : {}), ...(inc ? { cols_to_include: inc } : {}), ...(exc ? { cols_to_exclude: exc } : {}), output: io.stdout });
  return EXIT.ok;
}

async function cmdProfile(p: Parsed, io: CliIO): Promise<number> {
  const usage = "spinoml profile <data> [--save profile.json]";
  need(p, 1, usage);
  noMore(p, 1, usage);
  const d = await Dataset.load(p.positional[0]!);
  printProfile(d, { output: io.stdout });
  const save = one(p, "--save");
  if (save) io.stdout.write(`Written: ${await saveProfile(d, save)}\n`);
  return EXIT.ok;
}

function summaryLines(r: TrainingResult): string {
  const lines = [`${r.algorithm_id} (${r.task}) on ${r.n_train_rows} training rows, ${r.features.length} features${r.target ? `, target ${r.target}` : ""}`];
  for (const [set, ms] of Object.entries(r.summary)) {
    const shown = Object.entries(ms).filter(([, v]) => (v as { mean: number | null }).mean !== null).slice(0, 6);
    if (shown.length) lines.push(`  ${set}: ${shown.map(([k, v]) => `${k} ${Number((v as { mean: number }).mean).toPrecision(4)}`).join(", ")}`);
  }
  return `${lines.join("\n")}\n`;
}

async function cmdTrain(p: Parsed, io: CliIO): Promise<number> {
  const usage = "spinoml train <model_id> <target|-> <data> [--params params.json] [--features a,b | --exclude-features c] [--config training_config.json] [--checkpoint-every N --checkpoint-dir DIR] [--resume checkpoint.json] [-o model.json] [--no-signals]";
  need(p, 3, usage);
  noMore(p, 3, usage);
  const [modelId, targetArg, data] = p.positional as [string, string, string];
  const paramsFile = one(p, "--params");
  const model = new Model(modelId, paramsFile ? json(paramsFile, "the parameters file") : {});
  const every = int(one(p, "--checkpoint-every"), "--checkpoint-every");
  const dir = one(p, "--checkpoint-dir");
  if (every !== undefined && !dir) throw new UsageError("--checkpoint-every needs --checkpoint-dir.");
  const config = one(p, "--config");
  const resume = one(p, "--resume");
  const out = one(p, "-o") ?? one(p, "--output");
  const inc = list(one(p, "--features"));
  const exc = list(one(p, "--exclude-features"));
  if (inc && exc) throw new UsageError("Give --features or --exclude-features, not both.");
  const run = model.train(targetArg === "-" ? null : targetArg, data, {
    ...(inc ? { features: { include: inc } } : exc ? { features: { exclude: exc } } : {}),
    ...(config ? { config } : {}),
    ...(resume ? { resume_from: resume } : {}),
    ...(dir ? { checkpoint: { ...(every !== undefined ? { every_epochs: every } : {}), directory: dir } } : {}),
  });
  run.on("log", (m: string) => io.stderr.write(`${m}\n`));
  run.on("epoch", (e: { epoch: number; epochs: number | null; loss: number }) => io.stderr.write(`epoch ${e.epoch}${e.epochs ? `/${e.epochs}` : ""}: loss ${e.loss.toPrecision(5)}\n`));
  run.on("checkpoint", (c: { path: string | null; epoch: number }) => c.path && io.stderr.write(`checkpoint (epoch ${c.epoch}): ${c.path}\n`));
  // Ctrl+C: pause (or cancel) the first time, stop at once the second time.
  let interrupts = 0;
  let resolvePaused!: (code: number) => void;
  const pausedNow = new Promise<number>((res) => (resolvePaused = res));
  const onSigint = () => {
    interrupts++;
    if (interrupts === 1 && run.pausable) {
      io.stderr.write("Pausing at the next checkpoint… (Ctrl+C again to stop at once)\n");
      void run.pause().then(
        async (info) => {
          if (!info) return;
          let file = info.path;
          if (!file) {
            const cp = TrainingRun.pausedCheckpointOf(run);
            if (!cp) return;
            file = path.join(io.cwd ?? process.cwd(), checkpointFileName(cp));
            await writeAtomic(file, serializeCheckpoint(cp));
          }
          io.stdout.write(`Paused at epoch ${info.epoch} of ${info.epochs}. Checkpoint: ${file}\nResume with: spinoml train ${[modelId, targetArg, data, ...(paramsFile ? ["--params", paramsFile] : []), ...(inc ? ["--features", inc.join(",")] : []), ...(exc ? ["--exclude-features", exc.join(",")] : []), ...(config ? ["--config", config] : []), ...(dir ? ["--checkpoint-dir", dir] : []), ...(every !== undefined ? ["--checkpoint-every", String(every)] : []), ...(out ? ["-o", out] : [])].map(shellQuote).join(" ")} --resume ${shellQuote(file)}\n`);
          resolvePaused(EXIT.paused);
        },
        () => undefined,
      );
    } else if (interrupts === 1) {
      io.stderr.write("Cancelling… (Ctrl+C again to stop at once)\n");
      void run.cancel();
    } else {
      io.stderr.write("Stopping.\n");
      void run.cancel({ force: true });
    }
  };
  const signals = io.signals !== false && !p.flags.has("--no-signals");
  if (signals) process.on("SIGINT", onSigint);
  try {
    const done = run.then((r) => r);
    done.catch(() => undefined);
    const result = await Promise.race([done, pausedNow]);
    if (typeof result === "number") {
      // Paused: the run waits for resume(); end it here (the checkpoint is kept).
      await run.cancel();
      return result;
    }
    io.stdout.write(summaryLines(result));
    for (const w of result.warnings) io.stderr.write(`warning: ${w}\n`);
    if (out) io.stdout.write(`Model: ${await result.model.save(out)}\n`);
    return EXIT.ok;
  } catch (err) {
    if (isCancellation(err)) {
      io.stderr.write("Cancelled.\n");
      return EXIT.cancelled;
    }
    throw err;
  } finally {
    if (signals) process.removeListener("SIGINT", onSigint);
  }
}

const shellQuote = (s: string) => (/^[\w@%+=:,./-]+$/.test(s) ? s : `'${s.replace(/'/g, "'\\''")}'`);

async function cmdPredict(p: Parsed, io: CliIO): Promise<number> {
  const usage = "spinoml predict <model.json> <data> [--rows 0:50:2 | 1,5,-1] [--threshold t] [--data-state raw|preprocessed] [-o predictions.csv]";
  need(p, 2, usage);
  noMore(p, 2, usage);
  const model = await Model.load(p.positional[0]!);
  const t = one(p, "--threshold");
  if (t !== undefined && !/^\d*\.?\d+$/.test(t)) throw new UsageError(`--threshold is a probability (got "${t}").`);
  const state = one(p, "--data-state");
  if (state !== undefined && state !== "raw" && state !== "preprocessed") throw new UsageError('--data-state is "raw" or "preprocessed".');
  const o = await model.predict(p.positional[1]!, rowsOption(one(p, "--rows")), { ...(t !== undefined ? { threshold: Number(t) } : {}), ...(state ? { data_state: state as "raw" | "preprocessed" } : {}) });
  const out = one(p, "-o") ?? one(p, "--output");
  for (const w of o.warnings) io.stderr.write(`warning: ${w}\n`);
  if (out) io.stdout.write(`Predictions (${o.predictions.length} rows): ${await o.saveCsv(out)}\n`);
  else {
    io.stdout.write("row,prediction\n");
    o.predictions.forEach((v, k) => io.stdout.write(`${o.row_indexes[k]},${String(v)}\n`));
  }
  if (o.metrics.status === "computed") {
    const vals = Object.entries(o.metrics.values!).filter(([, v]) => v.value !== null).slice(0, 8);
    io.stdout.write(`Metrics (${o.metrics.n} rows): ${vals.map(([k, v]) => `${k} ${Number(v.value).toPrecision(4)}`).join(", ")}\n`);
  } else io.stdout.write(`Metrics: ${o.metrics.reason ?? o.metrics.status}\n`);
  return EXIT.ok;
}

async function cmdChart(p: Parsed, io: CliIO): Promise<number> {
  const usage = "spinoml chart <kind> <data> [--model model.json] [--columns a,b] [--group-by c] [--facet-by c] [--option key=value]... -o chart.svg";
  need(p, 2, usage);
  noMore(p, 2, usage);
  const out = one(p, "-o") ?? one(p, "--output");
  if (!out) throw new UsageError(`-o is required (.svg, .png, .pdf, .csv, .json or .html). Usage: ${usage}`);
  const [kind, data] = p.positional as [string, string];
  const d = await Dataset.load(data);
  const modelFile = one(p, "--model");
  const options: Record<string, unknown> = {};
  for (const kv of p.options.get("--option") ?? []) {
    const eq = kv.indexOf("=");
    if (eq <= 0) throw new UsageError(`--option is key=value (got "${kv}").`);
    const raw = kv.slice(eq + 1);
    let v: unknown = raw;
    try {
      v = JSON.parse(raw);
    } catch {
      v = raw;
    }
    options[kv.slice(0, eq)] = v;
  }
  // A model file: its predictions on the data are what the model charts show (Visualize Data › outputs).
  const ctx = modelFile ? { output: await (await Model.load(modelFile)).predict(d) } : { dataset: d };
  const groupBy = one(p, "--group-by");
  const facetBy = one(p, "--facet-by");
  const columns = list(one(p, "--columns"));
  const c = await Chart.create(kind, ctx, { ...(columns ? { columns } : {}), ...(groupBy ? { group_by: groupBy } : {}), ...(facetBy ? { facet_by: facetBy } : {}), ...(Object.keys(options).length ? { options } : {}) });
  for (const w of c.warnings) io.stderr.write(`warning: ${w}\n`);
  io.stdout.write(`${c.label}: ${await c.save(out)}\n`);
  return EXIT.ok;
}

const COMMANDS: Record<string, { valued: string[]; flags: string[]; run: (p: Parsed, io: CliIO) => Promise<number> }> = {
  run: { valued: ["-o", "--output"], flags: [], run: cmdRun },
  fix: { valued: ["-o", "--output", "--steps", "--save-script"], flags: ["--drop-empty"], run: cmdFix },
  print: { valued: ["--rows", "--start", "--step", "--include", "--exclude"], flags: [], run: cmdPrint },
  profile: { valued: ["--save"], flags: [], run: cmdProfile },
  train: { valued: ["--params", "--features", "--exclude-features", "--config", "--checkpoint-every", "--checkpoint-dir", "--resume", "-o", "--output"], flags: ["--no-signals"], run: cmdTrain },
  predict: { valued: ["--rows", "--threshold", "--data-state", "-o", "--output"], flags: [], run: cmdPredict },
  chart: { valued: ["--model", "--columns", "--group-by", "--facet-by", "--option", "-o", "--output"], flags: [], run: cmdChart },
};

/** Run one command; returns the exit code (the bin sets it). */
export async function runCli(argv: readonly string[], io: CliIO = { stdout: process.stdout, stderr: process.stderr }): Promise<number> {
  const [cmd, ...rest] = argv;
  if (!cmd || cmd === "--help" || cmd === "-h" || cmd === "help") {
    io.stdout.write(USAGE);
    return cmd ? EXIT.ok : EXIT.error;
  }
  if (cmd === "--version" || cmd === "-v") {
    io.stdout.write(`spinoml ${SDK_VERSION} (engine ${ENGINE_ID})\n`);
    return EXIT.ok;
  }
  const c = COMMANDS[cmd];
  if (!c) {
    io.stderr.write(`spinoml: unknown command "${cmd}".\n\n${USAGE}`);
    return EXIT.error;
  }
  try {
    if (rest.includes("--help") || rest.includes("-h")) {
      io.stdout.write(USAGE);
      return EXIT.ok;
    }
    return await c.run(parse(rest, c.valued, c.flags), io);
  } catch (err) {
    if (err instanceof UsageError) io.stderr.write(`spinoml ${cmd}: ${err.message}\n`);
    else if (isCancellation(err)) {
      io.stderr.write("Cancelled.\n");
      return EXIT.cancelled;
    } else if (err instanceof SpinoMLError) io.stderr.write(`spinoml ${cmd}: ${err.name}: ${err.message}\n`);
    else io.stderr.write(`spinoml ${cmd}: ${(err as Error)?.stack ?? String(err)}\n`);
    return EXIT.error;
  } finally {
    await SpinoML.close();
  }
}
