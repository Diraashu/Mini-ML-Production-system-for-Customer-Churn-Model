"""Feature engineering shared by training AND serving (avoids skew)."""
import pandas as pd

# The 8 add-on services a customer can have
SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Works on many rows (training)
    or a single row (serving) - same code, no skew."""
    df = df.copy()

    # F1: tenure bucket - churn risk differs sharply by customer age
    df["tenure_bucket"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 100],
        labels=["0-12m", "12-24m", "24-48m", "48m+"]).astype(str)

    # F2: number of services subscribed (aggregation)
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)

    # F3: average monthly spend over customer lifetime (ratio)
    df["avg_monthly_spend"] = (
        df["TotalCharges"] / df["tenure"].replace(0, 1))

    # F4: new-customer flag - first 6 months are highest churn risk
    df["is_new_customer"] = (df["tenure"] < 6).astype(int)

    # F5: automatic payment flag - manual payers churn more
    df["auto_payment"] = (
        df["PaymentMethod"].str.contains("automatic", case=False)
        .astype(int))

    # F6: spend per service (ratio) - price sensitivity signal
    df["spend_per_service"] = (
        df["MonthlyCharges"] / (df["num_services"] + 1))

    return df