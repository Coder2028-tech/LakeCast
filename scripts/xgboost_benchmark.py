import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:
    raise SystemExit("Run: pip install xgboost")

DATA_PATH = "data/tabular_features_clean.csv"
SEEDS = [0, 1, 2, 3, 4]
TIER_EDGES = [10, 20, 40]
FEATS = ["chl_a_lag1", "chl_a_lag2", "temp_lag1", "temp_lag2", "phosphorus"]


def to_tier(v):
    return np.digitize(np.asarray(v, dtype=float), TIER_EDGES)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values(["lake", "date"])
    for lag in (1, 2):
        df[f"chl_a_lag{lag}"] = df.groupby("lake")["chl_a"].shift(lag)
        df[f"temp_lag{lag}"] = df.groupby("lake")["temp"].shift(lag)
    df["target"] = df.groupby("lake")["chl_a"].shift(-1)
    df = df.dropna(subset=FEATS + ["target"])

    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        lakes = np.asarray(df["lake"].unique(), dtype=object); rng.shuffle(lakes)
        nt = max(1, int(len(lakes) * 0.2)); tl = set(lakes[:nt])
        te = df[df["lake"].isin(tl)]; tr = df[~df["lake"].isin(tl)]

        m = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=seed,
                         n_jobs=-1)
        m.fit(tr[FEATS], tr["target"])
        p = m.predict(te[FEATS])
        y = te["target"].to_numpy()
        rows.append((np.sqrt(mean_squared_error(y, p)),
                     r2_score(y, p),
                     np.mean(to_tier(y) == to_tier(p))))
        print(f"seed {seed} done")

    a = np.array(rows)
    (rmse, r2, ta) = a.mean(0); (sr, s2, st) = a.std(0)
    print(f"\n{'XGBoost':18s}{'RMSE':>14s}{'R2':>14s}{'tier_acc':>14s}")
    print(f"{'':18s}{rmse:7.2f}±{sr:4.2f}{r2:9.3f}±{s2:.3f}{ta:9.3f}±{st:.3f}")
    print("\nFor comparison (from your prior runs):")
    print(f"{'RF':18s}{'36.92':>8s}{'':6s}{'0.301':>9s}{'':5s}{'0.512':>9s}")
    print(f"{'GRU':18s}{'30.99':>8s}{'':6s}{'0.380':>9s}{'':5s}{'0.554':>9s}")

    json.dump({"xgboost": {"rmse": [rmse, sr], "r2": [r2, s2], "tier_acc": [ta, st]}},
              open("results/xgboost_benchmark.json", "w"), indent=2)
    print("\nSaved -> results/xgboost_benchmark.json")


if __name__ == "__main__":
    main()