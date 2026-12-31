"""The linear regression of step 4 with pandas and scikit-learn, from the raw file to the predictions."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ours = json.load(open("compare.json"))
houses = pd.read_csv("housing.csv")
houses["rooms_per_household"] = houses.total_rooms / houses.households
houses["people_per_household"] = houses.population / houses.households
y = houses.pop("median_house_value")
prepare = make_column_transformer(
    (SimpleImputer(strategy="median"), ["total_bedrooms"]),
    (OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"]),
    remainder="passthrough",
    sparse_threshold=0,
)
model = make_pipeline(prepare, LinearRegression()).fit(houses.iloc[ours["train"]], y.iloc[ours["train"]])
theirs = model.predict(houses.iloc[ours["test"]])
worst = np.max(np.abs(theirs - ours["predictions"]) / np.maximum(1, np.abs(theirs)))
mae = mean_absolute_error(y.iloc[ours["validation"]], model.predict(houses.iloc[ours["validation"]]))
assert worst < 1e-8, f"a prediction differs from scikit-learn's by {worst:.1e}"
assert abs(mae - ours["mae"]) < 1e-6 * mae, f"the error is {ours['mae']}, scikit-learn's {mae}"
print(f"same {len(theirs)} predictions as scikit-learn (largest relative difference {worst:.0e})")
