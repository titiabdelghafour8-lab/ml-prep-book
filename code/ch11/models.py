"""The two models of the chapter, as scikit-learn pipelines."""
from __future__ import annotations

from demand import NUMBERS
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


# [snip:ridge]
def ridge_pipeline(alpha: float = 100.0) -> Pipeline:
    columns = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(), StandardScaler()), NUMBERS),
        ("kind", OneHotEncoder(handle_unknown="ignore"), ["kind"]),
    ])
    return Pipeline([("columns", columns), ("ridge", Ridge(alpha=alpha))])
# [/snip]


# [snip:trees]
def tree_pipeline(**settings: object) -> Pipeline:
    encode = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    columns = ColumnTransformer([("kind", encode, ["kind"])], remainder="passthrough")
    defaults = {"max_iter": 60, "learning_rate": 0.05, "max_leaf_nodes": 8, "random_state": 0}
    trees = HistGradientBoostingRegressor(**(defaults | settings))
    return Pipeline([("columns", columns), ("trees", trees)])
# [/snip]
