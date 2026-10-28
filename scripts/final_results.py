import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "data/tabular_features_clean.csv"
SEEDS = [0, 1, 2, 3, 4]
TIER_EDGES = [10, 20, 40]
SEQ_LEN = 3
HIDDEN = 32
MAX_EPOCHS = 1000
LR = 0.01
PATIENCE = 50
VAL_FRAC = 0.2


def to_tier(v):
    return np.digitize(np.asarray(v, dtype=float), TIER_EDGES)


def metrics(y, p):
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    r2 = float(r2_score(y, p)) if len(y) > 1 else float("nan")
    tacc = float(np.mean(to_tier(y) == to_tier(p)))
    return rmse, r2, tacc


def split_lakes(lakes_arr, seed):
    rng = np.random.default_rng(seed)
    lakes = np.asarray(np.unique(lakes_arr), dtype=object)
    rng.shuffle(lakes)
    nt = max(1, int(len(lakes) * 0.2))
    return set(lakes[:nt])

def baseline_metrics(df, seed):
    d = df.copy()
    d["persist"] = d.groupby("lake")["chl_a"].shift(0)
    d["target"] = d.groupby("lake")["chl_a"].shift(-1)
    d["lake_expmed"] = d.groupby("lake")["chl_a"].apply(
        lambda s: s.expanding().median()).reset_index(level=0, drop=True)
    d = d.dropna(subset=["persist", "target", "lake_expmed"])

    test_lakes = split_lakes(d["lake"].to_numpy(), seed)
    te = d[d["lake"].isin(test_lakes)]
    tr = d[~d["lake"].isin(test_lakes)]
    y = te["target"].to_numpy()
    gmed = tr["target"].median()

    return {
        "global_median":   metrics(y, np.full(len(te), gmed)),
        "per_lake_expmed": metrics(y, te["lake_expmed"].to_numpy()),
        "persistence":     metrics(y, te["persist"].to_numpy()),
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
    te = d[d["lake"].isin(tl)]; tr = d[~d["lake"].isin(tl)]
    m = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed)
    m.fit(tr[feats], tr["target"])
    return metrics(te["target"].to_numpy(), m.predict(te[feats]))


class Seq(nn.Module):
    def __init__(self, nf, kind):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        o, _ = self.rnn(x); return self.head(o[:, -1, :]).squeeze(-1)


def seq_metrics(df, kind, seed):
    feats = ["chl_a", "temp", "phosphorus"]
    X, y, lk = [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=feats).reset_index(drop=True)
        for i in range(len(g) - SEQ_LEN):
            t = g.loc[i + SEQ_LEN, "chl_a"]
            if pd.isna(t):
                continue
            X.append(g.loc[i:i+SEQ_LEN-1, feats].to_numpy(dtype=np.float32))
            y.append(np.float32(t)); lk.append(lake)
    X = np.array(X); y = np.array(y); lk = np.array(lk, dtype=object)
    tl = split_lakes(lk, seed)
    tm = np.array([x in tl for x in lk])
    Xtr_all, ytr_all = X[~tm], y[~tm]; Xte, yte = X[tm], y[tm]
    r2 = np.random.default_rng(seed); order = r2.permutation(len(Xtr_all))
    nv = max(1, int(len(order) * VAL_FRAC)); vi, ti = order[:nv], order[nv:]
    Xtr, ytr = Xtr_all[ti], ytr_all[ti]; Xva, yva = Xtr_all[vi], ytr_all[vi]
    nf = len(feats)
    mean = Xtr.reshape(-1, nf).mean(0); std = Xtr.reshape(-1, nf).std(0); std[std == 0] = 1
    nrm = lambda a: (a - mean) / std
    ym, ys = ytr.mean(), ytr.std(); ys = ys if ys != 0 else 1.0
    Xt = torch.tensor(nrm(Xtr)); yt = torch.tensor((ytr - ym) / ys)
    Xv = torch.tensor(nrm(Xva)); yv = torch.tensor((yva - ym) / ys)
    Xe = torch.tensor(nrm(Xte))
    torch.manual_seed(seed)
    m = Seq(nf, kind); opt = torch.optim.Adam(m.parameters(), lr=LR); lf = nn.MSELoss()
    best, st, since = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        m.train(); opt.zero_grad(); l = lf(m(Xt), yt); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lf(m(Xv), yv).item()
        if vl < best - 1e-5:
            best, since = vl, 0; st = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            since += 1
        if since >= PATIENCE:
            break
    if st:
        m.load_state_dict(st)
    m.eval()
    with torch.no_grad():
        p = m(Xe).numpy() * ys + ym
    return metrics(yte, p)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values(["lake", "date"])
    print(f"Full data: {len(df)} rows, {df['lake'].nunique()} lakes\n")

    agg = {} 
    def add(name, tup):
        agg.setdefault(name, []).append(tup)

    for seed in SEEDS:
        for name, m in baseline_metrics(df, seed).items():
            add(name, m)
        add("RF", rf_metrics(df, seed))
        add("LSTM", seq_metrics(df, "lstm", seed))
        add("GRU", seq_metrics(df, "gru", seed))
        print(f"seed {seed} done")

    order = ["global_median", "per_lake_expmed", "persistence", "RF", "LSTM", "GRU"]
    print(f"\n{'method':18s}{'RMSE':>14s}{'R2':>14s}{'tier_acc':>14s}")
    out = {}
    for name in order:
        a = np.array(agg[name])
        rmse, r2, tacc = a.mean(0); srmse, sr2, stacc = a.std(0)
        print(f"{name:18s}{rmse:7.2f}±{srmse:4.2f}{r2:9.3f}±{sr2:.3f}{tacc:9.3f}±{stacc:.3f}")
        out[name] = {"rmse": [rmse, srmse], "r2": [r2, sr2], "tier_acc": [tacc, stacc]}

    json.dump(out, open("results/final_results.json", "w"), indent=2)
    print("\nSaved -> results/final_results.json")


if __name__ == "__main__":
    main()