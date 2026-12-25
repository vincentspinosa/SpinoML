"""MLP initialisations, statistically (Proving scientific accuracy §3.4.4): the theoretical variance of each
scheme (torch.nn.init conventions: He / kaiming fan_in with gain √2, Glorot / xavier, LeCun, nn.Linear's
default U(±1/√fan_in)), a Kolmogorov–Smirnov test of SpinoML's draws against that distribution (p ≥ 0.001,
else the reference fails), and the biases (0, or U(±1/√fan_in) for the torch default).
Output: [variance, mean, 1 (distribution test passed), bias summary]."""
import json, math, sys
import numpy as np
from scipy import stats

SPEC = {
    "he_normal": ("norm", lambda fi, fo: 2.0 / fi),
    "he_uniform": ("unif", lambda fi, fo: math.sqrt(6.0 / fi)),
    "glorot_normal": ("norm", lambda fi, fo: 2.0 / (fi + fo)),
    "glorot_uniform": ("unif", lambda fi, fo: math.sqrt(6.0 / (fi + fo))),
    "lecun_normal": ("norm", lambda fi, fo: 1.0 / fi),
    "lecun_uniform": ("unif", lambda fi, fo: math.sqrt(3.0 / fi)),
    "torch_default": ("unif", lambda fi, fo: 1.0 / math.sqrt(fi)),
}


def one(item, c):
    w = np.array(c["w"], float)
    b = np.array(c["b"], float)
    fam, f = SPEC[item]
    v = f(c["fanIn"], c["fanOut"])
    if fam == "norm":
        var, dist = v, stats.norm(0, math.sqrt(v))
    else:
        var, dist = v * v / 3.0, stats.uniform(-v, 2 * v)
        if np.abs(w).max() > v:
            raise AssertionError(f"{item}: a draw outside ±{v}")
    p = stats.kstest(w, dist.cdf).pvalue
    if p < 1e-3:
        raise AssertionError(f"{item}: KS p = {p:.2e} against the theoretical distribution")
    if item == "torch_default":
        bb = 1.0 / math.sqrt(c["fanIn"])
        if np.abs(b).max() > bb:
            raise AssertionError("bias outside its bound")
        bias = bb * bb / 3.0
    else:
        bias = 0.0
    # Compared scaled: variance / theoretical → 1; the mean in units of its standard error × (tol / 5) → 0;
    # the torch-default bias variance / theoretical → 1 (other schemes: max |bias| → 0).
    return [1.0, 0.0, 1.0, 1.0 if item == "torch_default" else 0.0]


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
