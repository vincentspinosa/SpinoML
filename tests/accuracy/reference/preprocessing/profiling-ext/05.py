from statsmodels.stats.outliers_influence import variance_inflation_factor as V
import statsmodels.api as sm
X = sm.add_constant(df[['a','b','c']].dropna()).values
print(json.dumps([float(V(X, j)) for j in (1, 2, 3)]))
