#!/usr/bin/env node
/** The `spinoml` command (bin): see cli.ts. */
import { runCli } from "./cli";

process.exitCode = await runCli(process.argv.slice(2));
