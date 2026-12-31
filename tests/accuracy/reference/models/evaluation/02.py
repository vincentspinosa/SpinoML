import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
df = pd.DataFrame({"a": d["a"], "b": d["b"], "c": d["c"], "cat": d["cat"]})
m = make_pipeline(make_column_transformer((StandardScaler(), ["a","b","c"]), (OneHotEncoder(), ["cat"])), Ridge(alpha=2)).fit(df.iloc[tr], y[tr])
out({"p": m.predict(df.iloc[te])})
