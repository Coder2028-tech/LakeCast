import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
FEATS = ["chl_a", "temp", "phosphorus"]


def to_tier(v):
    return np.digitize(np.asarray(v, dtype=float), TIER_EDGES)


def metrics(y, p):
    return (float(np.sqrt(mean_squared_error(y, p))),
            float(r2_score(y, p)) if len(y) > 1 else float("nan"),
            float(np.mean(to_tier(y) == to_tier(p))))


def build(df):
    X, y, persist, expmed, lk = [], [], [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=FEATS).reset_index(drop=True)
        chl = g["chl_a"].to_numpy()
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            X.append(g.loc[i:i+SEQ_LEN-1, FEATS].to_numpy(dtype=np.float32))
            y.append(np.float32(t))
            persist.append(np.float32(chl[i + SEQ_LEN - 1])) 
            expmed.append(np.float32(np.median(chl[:i + SEQ_LEN]))) 
            lk.append(lake)
    return (np.array(X), np.array(y), np.array(persist),
            np.array(expmed), np.array(lk, dtype=object))


class GRUNet(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.rnn = nn.GRU(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        o, _ = self.rnn(x); return self.head(o[:, -1, :]).squeeze(-1)


def run_seed(X, y, persist, expmed, lk, seed):
    rng = np.random.default_rng(seed)
    lakes = np.asarray(np.unique(lk), dtype=object); rng.shuffle(lakes)
    nt = max(1, int(len(lakes) * 0.2)); test_lakes = set(lakes[:nt])
    tm = np.array([x in test_lakes for x in lk])
    Xtr_all, ytr_all = X[~tm], y[~tm]
    Xte, yte = X[tm], y[tm]
    pte, mte = persist[tm], expmed[tm]

    r2 = np.random.default_rng(seed); order = r2.permutation(len(Xtr_all))
    nv = max(1, int(len(order) * VAL_FRAC)); vi, ti = order[:nv], order[nv:]
    Xtr, ytr = Xtr_all[ti], ytr_all[ti]; Xva, yva = Xtr_all[vi], ytr_all[vi]

    nf = len(FEATS)
    mean = Xtr.reshape(-1, nf).mean(0); std = Xtr.reshape(-1, nf).std(0); std[std == 0] = 1
    nrm = lambda a: (a - mean) / std
    ym, ys = ytr.mean(), ytr.std(); ys = ys if ys != 0 else 1.0
    Xt = torch.tensor(nrm(Xtr)); yt = torch.tensor((ytr - ym) / ys)
    Xv = torch.tensor(nrm(Xva)); yv = torch.tensor((yva - ym) / ys)
    Xe = torch.tensor(nrm(Xte))

    torch.manual_seed(seed)
    m = GRUNet(nf); opt = torch.optim.Adam(m.parameters(), lr=LR); lf = nn.MSELoss()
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
        gpred = m(Xe).numpy() * ys + ym

    return {"GRU": metrics(yte, gpred),
            "persistence": metrics(yte, pte),
            "per_lake_expmed": metrics(yte, mte)}


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values(["lake", "date"])
    X, y, persist, expmed, lk = build(df)
    print(f"{len(X)} sequences, {len(np.unique(lk))} lakes\n")

    agg = {}
    for s in SEEDS:
        for name, m in run_seed(X, y, persist, expmed, lk, s).items():
            agg.setdefault(name, []).append(m)
        print(f"seed {s} done")

    print(f"\nMATCHED on GRU's exact test rows:")
    print(f"{'method':18s}{'RMSE':>14s}{'R2':>14s}{'tier_acc':>14s}")
    out = {}
    for name in ["GRU", "persistence", "per_lake_expmed"]:
        a = np.array(agg[name])
        (rmse, r2, ta) = a.mean(0); (sr, s2, st) = a.std(0)
        print(f"{name:18s}{rmse:7.2f}±{sr:4.2f}{r2:9.3f}±{s2:.3f}{ta:9.3f}±{st:.3f}")
        out[name] = {"rmse": [rmse, sr], "r2": [r2, s2], "tier_acc": [ta, st]}
    json.dump(out, open("results/matched_gru.json", "w"), indent=2)
    print("\nSaved -> results/matched_gru.json")


if __name__ == "__main__":
    main()