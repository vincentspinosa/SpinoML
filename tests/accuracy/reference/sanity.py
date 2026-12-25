"""Reference sanity (Proving scientific accuracy §5.2): each reference library reproduces a published value —
a table value or its own documentation example — so a broken reference environment is caught before any
comparison uses it. Output: one row per check, [name, value, published, ok]."""
import json, math, sys

checks = []


def check(name, value, published, tol=1e-6):
    ok = abs(float(value) - float(published)) <= tol * max(1.0, abs(float(published)))
    checks.append([name, float(value), float(published), ok])


import numpy as np
check("numpy percentile([1, 2, 3, 4], 25) (linear, NumPy docs)", np.percentile([1, 2, 3, 4], 25), 1.75, 0)
check("numpy histogram([1, 2, 1], bins=[0, 1, 2, 3]) counts (NumPy docs)", sum(c * 10 ** i for i, c in enumerate(np.histogram([1, 2, 1], bins=[0, 1, 2, 3])[0])), 0 + 2 * 10 + 1 * 100, 0)

from scipy import stats, special
check("Φ⁻¹(0.975) (normal table)", stats.norm.ppf(0.975), 1.959964)
check("t₀.₉₇₅ with 10 df (t table)", stats.t.ppf(0.975, 10), 2.228139)
check("χ²₀.₉₅ with 1 df (χ² table)", stats.chi2.ppf(0.95, 1), 3.841459)
check("F₀.₉₅ with (2, 10) df (F table)", stats.f.ppf(0.95, 2, 10), 4.102821)
check("Γ(1/2) = √π", special.gamma(0.5), math.sqrt(math.pi), 1e-15)
check("erf(1) (Abramowitz & Stegun 7.1)", special.erf(1.0), 0.8427007929497149, 1e-15)

from sklearn.metrics import r2_score, roc_auc_score, mean_squared_error, accuracy_score
check("r2_score (scikit-learn docs example)", r2_score([3, -0.5, 2, 7], [2.5, 0.0, 2, 8]), 0.9486081370449679, 1e-12)
check("roc_auc_score (scikit-learn docs example)", roc_auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75, 0)
check("mean_squared_error (scikit-learn docs example)", mean_squared_error([3, -0.5, 2, 7], [2.5, 0.0, 2, 8]), 0.375, 0)
check("accuracy_score (scikit-learn docs example)", accuracy_score([0, 1, 2, 3], [0, 2, 1, 3]), 0.5, 0)
from sklearn.linear_model import LinearRegression
X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
m = LinearRegression().fit(X, X @ np.array([1, 2]) + 3)
check("LinearRegression coef (scikit-learn docs example)", m.coef_[0] + 10 * m.coef_[1] + 100 * m.intercept_, 1 + 20 + 300, 1e-12)

import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
check("OLS slope of y = 2x + 1 (statsmodels)", sm.OLS([1, 3, 5, 7], sm.add_constant([0, 1, 2, 3])).fit().params[1], 2.0, 1e-12)
check("Wilson interval low, 1 of 10, 95 % (Newcombe 1998)", proportion_confint(1, 10, method="wilson")[0], 0.01787, 1e-3)

import pandas as pd
check("pandas mean skips NaN", pd.Series([1.0, 2.0, None]).mean(), 1.5, 0)
check("pandas Kendall τ-b of a tie-free reversal", pd.Series([1, 2, 3, 4]).corr(pd.Series([4, 3, 2, 1]), method="kendall"), -1.0, 0)

import torch
check("torch softplus(0) = ln 2", torch.nn.functional.softplus(torch.tensor(0.0, dtype=torch.float64)).item(), math.log(2), 1e-15)
check("torch sigmoid(0) = 1/2", torch.sigmoid(torch.tensor(0.0, dtype=torch.float64)).item(), 0.5, 0)

import mpmath
mpmath.mp.dps = 50
check("mpmath π to 50 digits", float(mpmath.pi - mpmath.mpf("3.1415926535897932384626433832795028841971693993751")) + 1.0, 1.0, 0)

print(json.dumps(checks))
sys.exit(0 if all(c[3] for c in checks) else 1)
