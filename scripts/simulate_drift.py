"""Create a drifted 'day 4': a price increase shifts MonthlyCharges +30%."""
import pandas as pd

df = pd.read_csv("data/incoming/day_3.csv")
df["MonthlyCharges"] = df["MonthlyCharges"] * 1.3
df.to_csv("data/incoming/day_4_drifted.csv", index=False)
print("Wrote data/incoming/day_4_drifted.csv")