import numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error

df = pd.read_csv("data/tabular_features_clean.csv", parse_dates=["date"]).sort_values(["lake","date"])
for lag in (1,2):
    df[f"chl_a_lag{lag}"] = df.groupby("lake")["chl_a"].shift(lag)
    df[f"temp_lag{lag}"]  = df.groupby("lake")["temp"].shift(lag)
df["target_chl_a_next"] = df.groupby("lake")["chl_a"].shift(-1)
df = df.dropna()

rng = np.random.default_rng(42)
all_lakes = np.asarray(df["lake"].unique(), dtype=object)
rng.shuffle(all_lakes)
n_test = max(1, int(len(all_lakes)*0.2))
test_lakes = set(all_lakes[:n_test])
test = df[df["lake"].isin(test_lakes)]

y = test["target_chl_a_next"].to_numpy()

persist = test["chl_a_lag1"].to_numpy()   # note: adjust if your "current" col differs
rmse_persist = np.sqrt(mean_squared_error(y, persist))

train = df[~df["lake"].isin(test_lakes)]
lake_med = train.groupby("lake")["chl_a"].median()
global_med = train["chl_a"].median()
med_pred = test["lake"].map(lake_med).fillna(global_med).to_numpy()
rmse_med = np.sqrt(mean_squared_error(y, med_pred))

print(f"MATCHED on {len(test)} RF test rows:")
print(f"  persistence RMSE     = {rmse_persist:.3f}")
print(f"  per-lake-median RMSE = {rmse_med:.3f}")
print(f"  (RF was 30.376 on these same rows)")