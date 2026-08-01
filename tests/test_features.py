"""Tests for the shared feature logic."""
import sys
sys.path.append(".")
import pandas as pd

from src.ml.features import build_features, SERVICE_COLS


def make_clean_row(tenure=0, monthly=50.0, total=0.0):
    row = {c: "No" for c in SERVICE_COLS}
    row.update({
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "PaymentMethod": "Electronic check",
    })
    return pd.DataFrame([row])


def test_new_customer_no_nan():
    """tenure=0 must NOT produce NaN (division-by-zero guard)."""
    df = build_features(make_clean_row(tenure=0))
    assert df["avg_monthly_spend"].iloc[0] == 0
    assert not df.isna().any().any()


def test_num_services_counts_yes():
    row = make_clean_row()
    row["PhoneService"] = "Yes"
    row["TechSupport"] = "Yes"
    df = build_features(row)
    assert df["num_services"].iloc[0] == 2


def test_tenure_bucket_labels():
    df = build_features(make_clean_row(tenure=30))
    assert df["tenure_bucket"].iloc[0] == "24-48m"