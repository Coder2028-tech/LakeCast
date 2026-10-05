import json
import os
import joblib, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "data/tabular_features_clean.csv"
MODEL_OUT = "models/rf_baseline.pkl"
RESULTS_OUT = "results/rf_baseline_results.json"
N_LAGS = 2

FEATURE_COLS = [
    "chl_a_lag1", "chl_a_lag2",
    "temp_lag1", "temp_lag2",
    "phosphorus",
]
def add_lag_features(df: pd.DataFrame, n_lags: int = N_LAGS) -> pd.DataFrame:
    df = df.copy()
    for lag in range(1, n_lags + 1):
        df[f"chl_a_lag{lag}"] = df.groupby("lake")["chl_a"].shift(lag)
        df[f"temp_lag{lag}"] = df.groupby("lake")["temp"].shift(lag)
    df["target_chl_a_next"] = df.groupby("lake")["chl_a"].shift(-1)
    return df

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values(["lake", "date"])

    print("Rows per lake (raw):")
    print(df.groupby("lake").size())

    df = add_lag_features(df)
    df = df.dropna()

    print("\nRows per lake (after building lag features + dropping incomplete rows):")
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

    X_train, y_train = train_df[FEATURE_COLS], train_df["target_chl_a_next"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target_chl_a_next"]

    rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)

    joblib.dump(rf, MODEL_OUT)

    preds = rf.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    print(f"Test set: {len(test_df)} rows across {test_df['lake'].nunique()} lakes")

    results = {
        "model": "RandomForest_baseline",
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

    print(f"RMSE: {rmse:.3f} | R2: {r2:.3f}")
    print(f"Saved model -> {MODEL_OUT}")
    print(f"Saved results -> {RESULTS_OUT}")

    top_feature = max(results["feature_importance"], key=results["feature_importance"].get)
    if top_feature == "chl_a_lag1" and results["feature_importance"][top_feature] > 0.6:
        print(
            "\n[NOTE] chl_a_lag1 dominates feature importance "
            f"({results['feature_importance'][top_feature]:.2f}). "
            "Model may be approximating a persistence baseline - worth "
            "addressing proactively with judges."
        )


if __name__ == "__main__":
    main()