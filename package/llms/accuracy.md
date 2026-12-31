# Proof of scientific accuracy

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Proof of scientific accuracy

SpinoML is a research tool: its numbers must be the numbers you would get from the libraries researchers already trust. This section says how that is proven, how you can reproduce the proof, and what it does not cover.

### How accuracy is tested

Every algorithm, preprocessing step, metric, chart and supporting computation is compared, number by number, with the library it matches: scikit-learn, SciPy, statsmodels, NumPy, pandas or PyTorch. Each comparison runs the same input through SpinoML's engine and through a standalone Python reference script, and checks every value against a tolerance, |SpinoML − reference| ≤ tolerance × max(1, |reference|).

- Cases: fixed reference datasets (hashed), edge cases (empty groups, ties, missing values, constant columns…) and, for closed-form computations, batches of random inputs.
- The whole way: from the files to the answers on new rows, for each of the 14 models and each of the 15 preparation steps that learn values. pandas, scikit-learn and NumPy read the same files, and do the same steps.
- Random computations (SpinoML's own generator, `xoshiro256**`) are proven twice: with the reference's randomness injected, so the results must match exactly, and by statistical equivalence over many seeds.
- The tests are tested: deliberate faults are put into the code one at a time (an off-by-one, n instead of n − 1, a sign, a lost tie-break…), and the comparisons must catch every one.
- The shipped file is the tested code: the engine in the package is checked byte for byte against the tested engine, and `npm run accuracy:platforms` checks that it gives the published results on your system, bit for bit.
- A gate fails the test run when an item ships without a comparison.

### Reproducing it

With the source code ([GitHub](https://github.com/vincentspinosa/SpinoML)), Node.js 22.12 or later and Python 3.10:

```bash
npm install
python3 -m venv .venv
.venv/bin/python3 -m pip install -r tests/accuracy/requirements.lock   # the pinned reference libraries
npm run asbuild                 # compile the engine
npm run accuracy                # every comparison, then the summary, the matrix and the gate
npm run accuracy:replicate      # your results against the published ones
```

A Docker image gives the same environment without installing Python packages: `docker build -f tests/accuracy/Dockerfile -t spinoml-accuracy .`. More commands are in the source code's `README.md`.

### The proof

Every algorithm, preprocessing step, metric and supporting computation is compared with the library it matches (scikit-learn, SciPy, statsmodels, NumPy, pandas, PyTorch), number by number, on a fixed set of reference datasets. For each one the table gives its status, the number of recorded comparisons, the tests passed, and the largest difference from the reference relative to its tolerance.

- Verified: at least 10 comparisons with the reference, edge cases included (and random inputs where they apply), all within tolerance.
- Compared: at least one comparison with the reference, all within tolerance.
- Tested, without a recorded comparison yet: covered by tests that check behaviour, but no number is compared with the reference yet.
- No reference test yet: nothing so far.

Every item is verified. The full accuracy report, `validation/report.html` in the source code, lists every comparison case, the statistical checks of random computations, the mutation runs and the runs on each system. It also gives the commands that reproduce every result on your own computer, with or without Docker; `npm run accuracy:replicate` then checks your results against the published ones.

The table of every item is on https://spinoml.com/#/docs/accuracy.

The traceability matrix (`validation/matrix.md`) and the mutation results (`validation/mutants.json`) are in the source code next to the report.

### What the tests do not cover

Three libraries compute things that SpinoML's comparisons do not test number by number:

- Apache ECharts draws the charts. The values each chart draws are computed by SpinoML's engine and tested; the drawing itself (positions of pixels, fonts) is ECharts'.
- Papa Parse splits a CSV, TSV or TXT file into fields (separator detection and quoting). Typing the fields (numbers, dates, missing values) is SpinoML's and tested.
- math.js parses the expressions of “New column from a formula”. The computation itself runs in SpinoML's engine and is tested.

Where SpinoML deliberately differs from a reference (for example its own reproducible random generator), the difference is documented on the item's page.
