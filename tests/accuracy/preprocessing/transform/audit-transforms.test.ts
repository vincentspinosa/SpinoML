/** The λ of Yeo-Johnson against scikit-learn's: the search is not limited to its starting interval, [−2, 2]. */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitYeoJohnsonLambda,
} from "../../../../src/engine/transforms-api";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

describe("Yeo-Johnson λ vs scikit-learn", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
  });

  // Strongly right-skewed data: x = u^(−1/4) − 1 → Yeo-Johnson λ ≈ −4 (outside the starting interval [−2, 2]).
  const yjData = Array.from({ length: 200 }, (_, i) => Math.pow((i + 1) / 201, -0.25) - 1);

  it("Yeo-Johnson λ = sklearn PowerTransformer λ, including λ < −2", () => {
    const ref = pyRef<{ lam: number }>(
      py("preprocessing/audit-transforms/01.py"),
      { x: yjData },
    );
    expect(ref.lam).toBeLessThan(-2);
    const lam = fitYeoJohnsonLambda(ex, yjData, yjData.map(() => true));
    expect(Math.abs(lam - ref.lam)).toBeLessThan(1e-5);
  });
});
