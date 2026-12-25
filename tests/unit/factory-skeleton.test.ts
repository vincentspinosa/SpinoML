import { describe, expect, it } from "vitest";
import {
  FACTORY_DEFAULT_MATRIX,
  matrixCompleteness,
} from "../../src/factory/matrix-skeleton";

describe("factory-default matrix skeleton", () => {
  it("has exactly 23 registry entries", () => {
    expect(FACTORY_DEFAULT_MATRIX).toHaveLength(23);
    expect(FACTORY_DEFAULT_MATRIX.map((e) => e.registryIndex)).toEqual(
      Array.from({ length: 23 }, (_, i) => i + 1),
    );
  });

  it("records factory seed 0; all 23 registry rows complete including MLP", () => {
    const completeness = matrixCompleteness();
    expect(completeness.complete).toBe(23);
    expect(completeness.skeleton).toBe(0);
    expect(FACTORY_DEFAULT_MATRIX[0]!.status).toBe("complete");
    expect(FACTORY_DEFAULT_MATRIX[1]!.status).toBe("complete");
    expect(FACTORY_DEFAULT_MATRIX[2]!.status).toBe("complete"); // lasso
    expect(FACTORY_DEFAULT_MATRIX[3]!.status).toBe("complete"); // elastic_net
    expect(FACTORY_DEFAULT_MATRIX[4]!.status).toBe("complete"); // dt reg
    expect(FACTORY_DEFAULT_MATRIX[5]!.status).toBe("complete"); // rf reg
    expect(FACTORY_DEFAULT_MATRIX[6]!.status).toBe("complete"); // gb reg
    expect(FACTORY_DEFAULT_MATRIX[7]!.status).toBe("complete"); // knn reg
    expect(FACTORY_DEFAULT_MATRIX[8]!.status).toBe("complete"); // svr
    expect(FACTORY_DEFAULT_MATRIX[9]!.status).toBe("complete"); // logistic
    expect(FACTORY_DEFAULT_MATRIX[10]!.status).toBe("complete"); // dt clf
    expect(FACTORY_DEFAULT_MATRIX[11]!.status).toBe("complete"); // rf clf
    expect(FACTORY_DEFAULT_MATRIX[12]!.status).toBe("complete"); // gb clf
    expect(FACTORY_DEFAULT_MATRIX[13]!.status).toBe("complete"); // knn clf
    expect(FACTORY_DEFAULT_MATRIX[14]!.status).toBe("complete"); // svc
    expect(FACTORY_DEFAULT_MATRIX[15]!.status).toBe("complete"); // gnb
    expect(FACTORY_DEFAULT_MATRIX[16]!.status).toBe("complete"); // mlp
    expect(FACTORY_DEFAULT_MATRIX[17]!.status).toBe("complete"); // kmeans
    expect(FACTORY_DEFAULT_MATRIX[18]!.status).toBe("complete"); // dbscan
    expect(FACTORY_DEFAULT_MATRIX[19]!.status).toBe("complete"); // agglomerative
    expect(FACTORY_DEFAULT_MATRIX[20]!.status).toBe("complete"); // gmm
    expect(FACTORY_DEFAULT_MATRIX[21]!.status).toBe("complete"); // pca
    expect(FACTORY_DEFAULT_MATRIX[22]!.status).toBe("complete"); // isolation_forest
    for (const entry of FACTORY_DEFAULT_MATRIX) {
      const seed = entry.parameters?.find((p) => p.id === "random_seed");
      expect(seed?.factoryValue).toBe(0);
      expect(seed?.nullable).toBe(false);
    }
  });
});

