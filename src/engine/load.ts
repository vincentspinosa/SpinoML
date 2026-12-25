import type { EngineExports, WasmStatus } from "./types";
import { ENGINE_ID } from "./types";

function abortImport(): WebAssembly.Imports {
  return {
    env: {
      abort(
        message: number,
        fileName: number,
        lineNumber: number,
        columnNumber: number,
      ): void {
        throw new Error(
          `AssemblyScript abort at ${fileName}:${lineNumber}:${columnNumber} (msg ptr ${message})`,
        );
      },
    },
  };
}

function possibleCauses(err: unknown): string[] {
  const detail = err instanceof Error ? err.message : String(err);
  return [
    "WebAssembly is missing or disabled in this browser.",
    "The browser is too old to compile or instantiate the SpinoML Wasm engine.",
    "A content blocker or enterprise policy blocked WebAssembly.",
    "The embedded Wasm module is corrupt or incomplete.",
    `Detected detail: ${detail}`,
  ];
}

/** Instantiate SpinoML engine from raw Wasm bytes. No JS numerical fallback. */
export async function instantiateEngine(
  wasmBytes: BufferSource,
): Promise<WasmStatus> {
  if (typeof WebAssembly === "undefined") {
    return {
      ok: false,
      causes: [
        "WebAssembly global is undefined.",
        "Use a current desktop Chrome, Edge, Firefox, or Safari build.",
        "If Wasm was disabled by policy, re-enable WebAssembly for this page.",
      ],
    };
  }
  try {
    const result = await WebAssembly.instantiate(wasmBytes, abortImport());
    const exports = result.instance.exports as unknown as EngineExports;
    if (typeof exports.addF64 !== "function" || !exports.memory) {
      return {
        ok: false,
        causes: [
          "Wasm module instantiated but required engine exports are missing.",
          ...possibleCauses(new Error("missing exports")),
        ],
      };
    }
    // Prove the engine responds.
    const smoke = exports.addF64(1, 1);
    if (smoke !== 2) {
      return {
        ok: false,
        causes: [
          `Engine smoke check failed (addF64(1,1)=${smoke}).`,
          "Refuse to open computation pages.",
        ],
      };
    }
    return { ok: true, exports };
  } catch (err) {
    return { ok: false, causes: possibleCauses(err) };
  }
}

export function engineIdentity(exports: EngineExports): string {
  const major = exports.engineMajor();
  const minor = exports.engineMinor();
  const patch = exports.enginePatch();
  const simd = exports.simdEnabled() ? "simd:on" : "simd:off";
  return `${ENGINE_ID} (reported ${major}.${minor}.${patch}, ${simd})`;
}
