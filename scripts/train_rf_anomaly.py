import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "data/tabular_features_clean.csv"
MODEL_OUT = "models/rf_anomaly.pkl"
RESULTS_OUT = "results/rf_anomaly_results.json"
N_LAGS = 2

FEATURE_COLS = [
    "chl_a_anom_lag1", "chl_a_anom_lag2",
    "temp_lag1", "temp_lag2",
    "phosphorus",
]


def add_anomaly_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Expanding per-lake log-median baseline, using only prior rows (no leak)."""
    df = df.copy()
    df["log_chl"] = np.log1p(df["chl_a"])

    df["chl_base"] = (
        df.groupby("lake")["log_chl"]
          .apply(lambda s: s.shift(1).expanding().median())
          .reset_index(level=0, drop=True)
    )
    global_chl = df["log_chl"].shift(1).expanding().median()
    df["chl_base"] = df["chl_base"].fillna(global_chl)

    df["chl_a_anom"] = df["log_chl"] - df["chl_base"]
    return df


def add_lag_features(df: pd.DataFrame, n_lags: int = N_LAGS) -> pd.DataFrame:
    df = df.copy()
    for lag in range(1, n_lags + 1):
        df[f"chl_a_anom_lag{lag}"] = df.groupby("lake")["chl_a_anom"].shift(lag)
        df[f"temp_lag{lag}"] = df.groupby("lake")["temp"].shift(lag)
    df["target_anom_next"] = df.groupby("lake")["chl_a_anom"].shift(-1)
    df["target_base_next"] = df.groupby("lake")["chl_base"].shift(-1)
    return df


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values(["lake", "date"])

    df = add_anomaly_baseline(df)
    df = add_lag_features(df)
    df = df.dropna(subset=FEATURE_COLS + ["target_anom_next", "target_base_next"])

    print("Rows per lake after building features:")
    print(df.groupby("lake").size())
    print()

    rng = np.random.default_rng(42)
    all_lakes = np.asarray(df["lake"].unique(), dtype=object)
    rng.shuffle(all_lakes)
    n_test = max(1, int(len(all_lakes) * 0.2))
    test_lakes = set(all_lakes[:n_test])

    test_df = df[df["lake"].isin(test_lakes)]
    train_df = df[~df["lake"].isin(test_lakes)]

    if test_df.empty or train_df.empty:
        raise ValueError("Train or test split is empty. Check the 'lake' column.")

    print(f"Split: {len(all_lakes) - n_test} train lakes / {n_test} test lakes")

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["target_anom_next"]        # train on anomaly
    X_test = test_df[FEATURE_COLS]
    y_test_anom = test_df["target_anom_next"]
    base_test = test_df["target_base_next"]

    rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, MODEL_OUT)

    pred_anom = rf.predict(X_test)
    preds = np.expm1(pred_anom + base_test.to_numpy())
    y_test = np.expm1(y_test_anom.to_numpy() + base_test.to_numpy())

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    print(f"Test set: {len(test_df)} rows across {test_df['lake'].nunique()} lakes")
    print(f"\nRMSE: {rmse:.3f} | R2: {r2:.3f}")

    results = {
        "model": "RandomForest_per_lake_anomaly",
        "representation": "per-lake expanding log-median anomaly (leakage-safe)",
        "split": "random 80/20 lake-level holdout (seed 42)",
        "n_train_lakes": int(len(all_lakes) - n_test),
        "n_test_lakes": int(n_test),
        "rmse": rmse,
        "r2": r2,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "feature_importance": dict(
            zip(FEATURE_COLS, rf.feature_importances_.tolist())
        ),
    }
    with open(RESULTS_OUT, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved model   -> {MODEL_OUT}")
    print(f"Saved results -> {RESULTS_OUT}")

if __name__ == "__main__":
    main()