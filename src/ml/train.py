"""Training logic: build preprocessing + model pipeline."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_pipeline(df: pd.DataFrame, target: str) -> Pipeline:
    """One object = preprocessing + model. Saved as one file."""
    X = df.drop(columns=[target])

    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()

    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    return Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(max_iter=1000)),
    ])