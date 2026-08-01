"""Data loading and cleaning for the Telco churn dataset."""
import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    """Read the raw CSV exactly as downloaded."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning rules. Used by BOTH training and serving
    so the model always sees identically-prepared data."""
    df = df.copy()

    # TotalCharges is text with blanks for tenure=0 customers.
    # errors="coerce" turns non-numbers into NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # New customers haven't been billed yet -> 0, not missing.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Target: Yes/No -> 1/0 so models can use it.
    if "Churn" in df.columns:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # customerID identifies rows but must never be a feature.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    return df