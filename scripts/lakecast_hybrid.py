import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA = "data/tabular_features_clean.csv"
SEEDS = [0, 1, 2, 3, 4]
SEQ_LEN = 3
HIDDEN = 32
MAX_EPOCHS = 1000
LR = 0.01
PATIENCE = 50
VAL_FRAC = 0.2
TIER_EDGES = [10, 20, 40]


def tier(v):
    return np.digitize(np.asarray(v, float), TIER_EDGES)


def metrics(y, p):
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    r2 = float(r2_score(y, p)) if len(y) > 1 else float("nan")
    tacc = float(np.mean(tier(y) == tier(p)))
    return rmse, r2, tacc


def split_lakes(lk, seed):
    rng = np.random.default_rng(seed)
    lakes = np.asarray(np.unique(lk), dtype=object)
    rng.shuffle(lakes)
    return set(lakes[: max(1, int(len(lakes) * 0.2))])


# ----------------------------------------------------------------------------
# Part A: paper-protocol baselines and Random Forest
# ----------------------------------------------------------------------------
def baselines(df, seed):
    d = df.copy()
    d["persist"] = d.groupby("lake")["chl_a"].shift(0)
    d["target"] = d.groupby("lake")["chl_a"].shift(-1)
    d["expmed"] = (
        d.groupby("lake")["chl_a"]
        .apply(lambda s: s.expanding().median())
        .reset_index(level=0, drop=True)
    )
    d = d.dropna(subset=["persist", "target", "expmed"])
    tl = split_lakes(d["lake"].to_numpy(), seed)
    te = d[d["lake"].isin(tl)]
    tr = d[~d["lake"].isin(tl)]
    y = te["target"].to_numpy()
    gm = tr["target"].median()
    return {
        "global_median": metrics(y, np.full(len(te), gm)),
        "per_lake_expmed": metrics(y, te["expmed"].to_numpy()),
        "persistence": metrics(y, te["persist"].to_numpy()),
    }


def rf_metrics(df, seed):
    d = df.copy()
    for lag in (1, 2):
        d[f"chl_lag{lag}"] = d.groupby("lake")["chl_a"].shift(lag)
        d[f"temp_lag{lag}"] = d.groupby("lake")["temp"].shift(lag)
    d["target"] = d.groupby("lake")["chl_a"].shift(-1)
    feats = ["chl_lag1", "chl_lag2", "temp_lag1", "temp_lag2", "phosphorus"]
    d = d.dropna(subset=feats + ["target"])
    tl = split_lakes(d["lake"].to_numpy(), seed)
    te = d[d["lake"].isin(tl)]
    tr = d[~d["lake"].isin(tl)]
    m = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed)
    m.fit(tr[feats], tr["target"])
    return metrics(te["target"].to_numpy(), m.predict(te[feats]))


# ----------------------------------------------------------------------------
# Part B: matched sequence rows -- direct, residual, and blend
# ----------------------------------------------------------------------------
class Seq(nn.Module):
    def __init__(self, nf, kind):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1, :]).squeeze(-1)


def build_sequences(df):
    """One sequence per lead-up window; also the leakage-safe per-lake baseline
    (expanding chl-a median through the last input row) aligned to each target."""
    feats = ["chl_a", "temp", "phosphorus"]
    X, y, b, lk = [], [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=feats).reset_index(drop=True)
        if len(g) <= SEQ_LEN:
            continue
        em = g["chl_a"].expanding().median().to_numpy()
        arr = g[feats].to_numpy(np.float32)
        chl = g["chl_a"].to_numpy(np.float32)
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            X.append(arr[i : i + SEQ_LEN])
            y.append(np.float32(t))
            b.append(np.float32(em[i + SEQ_LEN - 1]))
            lk.append(lake)
    return (np.array(X), np.array(y, np.float32), np.array(b, np.float32), np.array(lk, object))


def train_model(Xtr, ytr, Xva, yva, Xte, kind, seed):
    """Full-batch training with early stopping; returns val and test predictions
    in the original target units (target normalised internally)."""
    nf = Xtr.shape[2]
    mean = Xtr.reshape(-1, nf).mean(0)
    std = Xtr.reshape(-1, nf).std(0)
    std[std == 0] = 1
    nrm = lambda a: ((a - mean) / std).astype(np.float32)
    ym, ys = ytr.mean(), ytr.std()
    ys = ys if ys != 0 else np.float32(1.0)
    Xt = torch.tensor(nrm(Xtr))
    yt = torch.tensor(((ytr - ym) / ys).astype(np.float32))
    Xv = torch.tensor(nrm(Xva))
    yv = torch.tensor(((yva - ym) / ys).astype(np.float32))
    Xe = torch.tensor(nrm(Xte))
    torch.manual_seed(seed)
    m = Seq(nf, kind)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    lf = nn.MSELoss()
    best, st, since = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        m.train()
        opt.zero_grad()
        lf(m(Xt), yt).backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            vl = lf(m(Xv), yv).item()
        if vl < best - 1e-5:
            best, since = vl, 0
            st = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            since += 1
        if since >= PATIENCE:
            break
    if st:
        m.load_state_dict(st)
    m.eval()
    with torch.no_grad():
        pv = m(Xv).numpy() * ys + ym
        pe = m(Xe).numpy() * ys + ym
    return pv, pe


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    print(f"rows {len(df)}  lakes {df['lake'].nunique()}")

    # ---- Part A ----
    agg = {}
    for s in SEEDS:
        for k, v in baselines(df, s).items():
            agg.setdefault(k, []).append(v)
        agg.setdefault("RF", []).append(rf_metrics(df, s))
    print("\n== Part A: paper-protocol baselines + Random Forest ==")
    print(f"{'method':18s}{'RMSE':>8s}{'R2':>8s}{'tier':>8s}")
    for k in ["global_median", "per_lake_expmed", "persistence", "RF"]:
        r, r2, t = np.array(agg[k]).mean(0)
        print(f"{k:18s}{r:8.2f}{r2:8.3f}{t:8.3f}")

    # ---- Part B ----
    X, y, b, lk = build_sequences(df)
    print(f"\n== Part B: matched sequence rows ({len(X)} sequences) ==")
    res = {}

    def add(k, m):
        res.setdefault(k, []).append(m)

    for seed in SEEDS:
        tl = split_lakes(lk, seed)
        tm = np.array([x in tl for x in lk])
        Xa, ya, ba = X[~tm], y[~tm], b[~tm]
        Xe, ye, be = X[tm], y[tm], b[tm]
        o = np.random.default_rng(seed).permutation(len(Xa))
        nv = max(1, int(len(o) * VAL_FRAC))
        vi, ti = o[:nv], o[nv:]
        Xtr, ytr, btr = Xa[ti], ya[ti], ba[ti]
        Xva, yva, bva = Xa[vi], ya[vi], ba[vi]
        add("baseline(per-lake median)", metrics(ye, be))
        for kind in ("lstm", "gru"):
            pv, pe = train_model(Xtr, ytr, Xva, yva, Xe, kind, seed)
            add(f"{kind}_direct", metrics(ye, pe))
            pvr, per = train_model(Xtr, ytr - btr, Xva, yva - bva, Xe, kind, seed)
            add(f"{kind}_residual", metrics(ye, be + per))
            d = bva - pv
            e = yva - pv
            den = float(np.dot(d, d))
            a = min(1.0, max(0.0, float(np.dot(d, e) / den) if den > 0 else 0.0))
            add(f"{kind}_blend", metrics(ye, a * be + (1 - a) * pe))
        print(f"  seed {seed} done")

    order = [
        "baseline(per-lake median)",
        "lstm_direct",
        "gru_direct",
        "lstm_residual",
        "gru_residual",
        "lstm_blend",
        "gru_blend",
    ]
    print(f"\n{'method':26s}{'RMSE':>9s}{'R2':>8s}{'tier':>8s}")
    out = {}
    for k in order:
        a = np.array(res[k])
        (r, r2, t), (sr, s2, st_) = a.mean(0), a.std(0)
        print(f"{k:26s}{r:6.2f}+/-{sr:4.2f}{r2:7.3f}{t:7.3f}")
        out[k] = {"rmse": [r, sr], "r2": [r2, s2], "tier": [t, st_]}

    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/hybrid_results.json", "w"), indent=2)
    print("\nsaved results/hybrid_results.json")


if __name__ == "__main__":
    main()
