"""The logistic regression of compare.mjs with pandas and scikit-learn, from the raw file to the probabilities."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ours = json.load(open("compare.json"))
names = "age,work_class,weight,education,education_years,marital_status,occupation,relationship,race,sex,capital_gain,capital_loss,hours_per_week,country,income".split(",")
people = pd.read_csv("adult.data", names=names, skipinitialspace=True, na_values="?")
rich = people.income == ">50K"
one_hot = make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"), OneHotEncoder(handle_unknown="ignore"))
prepare = make_column_transformer(
    (one_hot, ["work_class", "marital_status", "relationship", "occupation", "country"]),
    (StandardScaler(), ["age", "education_years", "capital_gain", "capital_loss", "hours_per_week"]),
    sparse_threshold=0,
)
model = make_pipeline(prepare, LogisticRegression(solver="newton-cg", tol=1e-10, max_iter=10000)).fit(people.iloc[ours["train"]], rich.iloc[ours["train"]])
theirs = model.predict_proba(people.iloc[ours["test"]])[:, 1]
worst = np.max(np.abs(theirs - ours["proba"]))
assert worst < 1e-6, f"a probability differs from scikit-learn's by {worst:.1e}"
print(f"same {len(theirs)} probabilities as scikit-learn (largest difference {worst:.0e})")
