import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "data/tabular_features_clean.csv"
MODEL_OUT = "models/lstm_anomaly.pt"
RESULTS_OUT = "results/lstm_anomaly_results.json"

SEQ_LEN = 3
HIDDEN_SIZE = 32
MAX_EPOCHS = 1000
LEARNING_RATE = 0.01
PATIENCE = 60
VAL_FRACTION = 0.2
SEED = 42

FEATURE_COLS = [
    "chl_a_anom",
    "temp",
    "phos_anom",
    "month_cos",
    "days_gap",
]

torch.manual_seed(SEED)
np.random.seed(SEED)


def classify_risk(chl_a: float) -> str:
    if chl_a < 10:
        return "Safe"
    elif chl_a < 20:
        return "Watch"
    elif chl_a < 40:
        return "Warning"
    return "Danger"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["lake", "date"]).copy()
    df["log_chl"] = np.log1p(df["chl_a"])
    df["log_phos"] = np.log1p(df["phosphorus"])

    df["chl_base"] = (
        df.groupby("lake")["log_chl"]
          .apply(lambda s: s.shift(1).expanding().median())
          .reset_index(level=0, drop=True)
    )
    df["phos_base"] = (
        df.groupby("lake")["log_phos"]
          .apply(lambda s: s.shift(1).expanding().median())
          .reset_index(level=0, drop=True)
    )
    global_chl = df["log_chl"].shift(1).expanding().median()
    global_phos = df["log_phos"].shift(1).expanding().median()
    df["chl_base"] = df["chl_base"].fillna(global_chl)
    df["phos_base"] = df["phos_base"].fillna(global_phos)

    df["chl_a_anom"] = df["log_chl"] - df["chl_base"]
    df["phos_anom"] = df["log_phos"] - df["phos_base"]

    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    df["days_gap"] = df.groupby("lake")["date"].diff().dt.days.fillna(0)
    df["days_gap"] = np.log1p(df["days_gap"])

    return df


def build_sequences(df: pd.DataFrame):
    X, y, lakes, bases = [], [], [], []
    needed = FEATURE_COLS + ["chl_a_anom", "chl_base"]
    for lake, group in df.groupby("lake"):
        g = group.dropna(subset=needed).reset_index(drop=True)
        for i in range(len(g) - SEQ_LEN):
            target = g.loc[i + SEQ_LEN, "chl_a_anom"]
            if pd.isna(target):
                continue
            X.append(g.loc[i:i + SEQ_LEN - 1, FEATURE_COLS].to_numpy(dtype=np.float32))
            y.append(np.float32(target))
            lakes.append(lake)
            bases.append(np.float32(g.loc[i + SEQ_LEN, "chl_base"]))
    return np.array(X), np.array(y), np.array(lakes, dtype=object), np.array(bases)


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def main():
    raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = prepare(raw)

    X, y_anom, lakes, bases = build_sequences(df)
    print(f"Built {len(X)} sequences across {len(set(lakes))} lakes\n")

    rng = np.random.default_rng(SEED)
    all_lakes = np.asarray(np.unique(lakes), dtype=object)
    rng.shuffle(all_lakes)
    n_test = max(1, int(len(all_lakes) * 0.2))
    test_lakes = set(all_lakes[:n_test])

    test_mask = np.array([lk in test_lakes for lk in lakes])
    train_mask = ~test_mask
    if test_mask.sum() == 0 or train_mask.sum() == 0:
        raise ValueError("Train or test split is empty.")

    X_all, y_all = X[train_mask], y_anom[train_mask]
    X_test, y_test_anom = X[test_mask], y_anom[test_mask]
    base_test = bases[test_mask]
    print(f"Split: {len(all_lakes) - n_test} train lakes / {n_test} test lakes")

    rng2 = np.random.default_rng(SEED)
    order = rng2.permutation(len(X_all))
    n_val = max(1, int(len(order) * VAL_FRACTION))
    val_idx, tr_idx = order[:n_val], order[n_val:]
    X_train, y_train = X_all[tr_idx], y_all[tr_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]

    print(f"Train seqs: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}\n")

    mean = X_train.reshape(-1, len(FEATURE_COLS)).mean(axis=0)
    std = X_train.reshape(-1, len(FEATURE_COLS)).std(axis=0)
    std[std == 0] = 1.0
    norm = lambda a: (a - mean) / std

    Xtr = torch.tensor(norm(X_train))
    ytr = torch.tensor(y_train)
    Xva = torch.tensor(norm(X_val))
    yva = torch.tensor(y_val)
    Xte = torch.tensor(norm(X_test))

    model = LSTMForecaster(n_features=len(FEATURE_COLS))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    best_val, best_state, since_improve, stopped_at = float("inf"), None, 0, MAX_EPOCHS
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(Xtr), ytr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()

        if val_loss < best_val - 1e-5:
            best_val, since_improve = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since_improve += 1

        if epoch % 100 == 0 or epoch == 1:
            print(f"  epoch {epoch:4d}  train {loss.item():.4f}  val {val_loss:.4f}")

        if since_improve >= PATIENCE:
            stopped_at = epoch
            print(f"\nEarly stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_anom = model(Xte).numpy()

    preds = np.expm1(pred_anom + base_test)
    y_test = np.expm1(y_test_anom + base_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds)) if len(y_test) > 1 else float("nan")

    actual_tiers = [classify_risk(v) for v in y_test]
    pred_tiers = [classify_risk(v) for v in preds]
    correct = sum(a == p for a, p in zip(actual_tiers, pred_tiers))
    tier_acc = correct / len(actual_tiers)

    print(f"\nTest set: {len(X_test)} sequences across {n_test} lakes")
    print(f"RMSE: {rmse:.3f} | R2: {r2:.3f}")
    print(f"Risk-tier accuracy: {correct}/{len(actual_tiers)} = {tier_acc:.1%}")
    print(f"Best val loss: {best_val:.4f} (stopped at epoch {stopped_at})")

    torch.save(model.state_dict(), MODEL_OUT)

    results = {
        "model": "LSTM_per_lake_anomaly",
        "representation": "per-lake expanding log-median anomaly (leakage-safe)",
        "extra_features": ["month_cos", "days_gap"],
        "seq_len": SEQ_LEN,
        "hidden_size": HIDDEN_SIZE,
        "epochs_trained": stopped_at,
        "best_val_loss": float(best_val),
        "split": "random 80/20 lake-level holdout (seed 42)",
        "n_train_lakes": int(len(all_lakes) - n_test),
        "n_test_lakes": int(n_test),
        "n_train_sequences": int(len(X_train)),
        "n_val_sequences": int(len(X_val)),
        "n_test_sequences": int(len(X_test)),
        "rmse": rmse,
        "r2": r2,
        "risk_tier_accuracy": tier_acc,
        "caveat": ("Baseline is an expanding per-lake median from each lake's "
                   "prior observations only (no future leakage). Held-out lakes "
                   "use their own accumulating history at prediction time, so this "
                   "tests generalization of bloom dynamics, not zero-shot "
                   "prediction for an unmonitored lake."),
    }
    with open(RESULTS_OUT, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved model   -> {MODEL_OUT}")
    print(f"Saved results -> {RESULTS_OUT}")


if __name__ == "__main__":
    main()