/** `signal: AbortSignal`: stops a computation, which then throws CancelledError. */
import { CancelledError, OptionError } from "./errors";

export function checkSignal(v: unknown, where: string): AbortSignal | undefined {
  if (v === undefined || v === null) return undefined;
  if (!(v instanceof AbortSignal)) throw new OptionError(`${where}: "signal" is an AbortSignal (new AbortController().signal).`, { option: "signal" });
  return v;
}

export function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw new CancelledError();
}
