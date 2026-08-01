"""Tests for the shared cleaning logic."""
import sys
sys.path.append(".")
import pandas as pd

from src.ml.data import clean


def make_raw_row(total_charges=" "):
    """Minimal fake raw row like the Kaggle CSV."""
    return pd.DataFrame([{
        "customerID": "0000-TEST",
        "tenure": 0,
        "TotalCharges": total_charges,
        "Churn": "No",
    }])


def test_blank_totalcharges_becomes_zero():
    df = clean(make_raw_row(" "))
    assert df["TotalCharges"].iloc[0] == 0


def test_churn_becomes_binary():
    df = clean(make_raw_row())
    assert df["Churn"].iloc[0] == 0


def test_customer_id_dropped():
    df = clean(make_raw_row())
    assert "customerID" not in df.columns