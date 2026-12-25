# Known failures that are not scientific problems

Some tests fail on some machines for a reason that is not a scientific problem: what SpinoML
computes is right, but the check depends on the machine. Each one is listed here so that nobody
takes it for a regression, and so that a real regression is never hidden behind it
(SDK Implementation §22.4).

Rules:

- A listed test is never edited, skipped or loosened to hide its failure.
- Only a failure whose cause is understood and shown to be outside SpinoML's computations is listed.
  Anything else is investigated as a bug.
- An entry is removed when the failure no longer happens.
- "Green" for the suites means: every test passes but the ones listed here.

## Failures

### `tests/accuracy/corpus.test.ts` › reference corpus › "generate.py --check regenerates the same bytes (reference environment)"

- **Fails on:** macOS on Apple Silicon, with numpy linked to Apple's Accelerate (the default numpy
  wheels for macOS arm64). Seen with `npm test` and `npm run accuracy`.
- **Passes on:** Linux (x86-64 and arm64) with the pinned reference environment
  (`uv pip install -r tests/accuracy/requirements.lock`).
- **Cause:** `tests/accuracy/corpus/generate.py` makes the reference corpus with numpy. Its matrix
  product (`y = X @ beta`, line 77) runs in Accelerate's BLAS on Apple Silicon, which rounds
  differently and prints "divide by zero / overflow / invalid value encountered in matmul"
  warnings. So 8 regenerated files (`reg_small`, `bin_small`, `multi_small`, `reg_medium`,
  `bin_medium`, `multi_medium`, `clusters`, `edge_imbalance`) differ from the committed bytes,
  and the test prints `{"files": 27, "mismatch": [...], "new": []}`.
- **Why it is not a scientific problem:** the committed corpus is unchanged and still matches its
  hashes. SpinoML's computations are compared with references computed from those committed
  files, never from a corpus regenerated on the machine, so no SpinoML result is affected.
- **Check that it is still only that:**
  1. The two other tests of the same file pass: "every file matches its hash and its declared
     shape" and "floats round-trip exactly and special values parse".
  2. The `mismatch` list printed is the 8 files above (or a subset), and `new` is empty.
  3. `npm run accuracy:corpus-check` passes on Linux with the pinned environment.
- **Last checked:** 25 December 2026.

## Messages that are not failures

These are printed by tests that pass. They are expected.

- **`Both esbuild and oxc options were set. oxc options will be used and esbuild options will be ignored.`**
  Printed by vitest at the start of `npm test`, `npm run accuracy` and the SDK tests: the
  configuration gives the Preact JSX options in the form both transformers read; vitest uses one.
- **jsdom's `Error: Not implemented: HTMLCanvasElement.prototype.getContext (without installing the canvas npm package)`** (with a stack trace).
  Printed by the UI tests (`tests/unit/*.test.tsx` that render charts): jsdom has no canvas, and
  ECharts' canvas renderer reports it; the tests check the pages, not the pixels.
- **`<metric> fuzz: N input(s) where scikit-learn's float64 result misses the 60-digit result by more than …`**
  (for example `davies_bouldin`), from `tests/accuracy/predictions/metrics/clustering.test.ts`: on
  those random inputs scikit-learn's own float64 rounding is further from the exact (60-digit)
  value than the tolerance, so SpinoML is compared with the exact value instead (§3.1.3 of the
  accuracy plan). It reports how often that happened.
- **`scale_minmax fuzz: N value(s) where scikit-learn's x·scale + min form is off the exact result …`**,
  from `tests/accuracy/preprocessing/normalization/scale_minmax.test.ts`: the same, for min-max
  scaling.
Last checked: 25 December 2026.
