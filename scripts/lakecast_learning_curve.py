import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score

DATA = "data/tabular_features_clean.csv"
SEQ_LEN, HIDDEN, MAX_EPOCHS, LR, PATIENCE, VAL_FRAC = 3, 32, 1000, 0.01, 50, 0.2
SEEDS = [0, 1, 2]
FRACS = [0.1, 0.25, 0.5, 0.75, 1.0]
TEAL = "#2a7f7a"


class Seq(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.rnn = nn.GRU(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1, :]).squeeze(-1)


def build_sequences(df):
    feats = ["chl_a", "temp", "phosphorus"]
    X, y, lk = [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=feats).reset_index(drop=True)
        if len(g) <= SEQ_LEN:
            continue
        arr = g[feats].to_numpy(np.float32)
        chl = g["chl_a"].to_numpy(np.float32)
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            X.append(arr[i : i + SEQ_LEN])
            y.append(np.float32(t))
            lk.append(lake)
    return np.array(X), np.array(y, np.float32), np.array(lk, object)


def train_eval(Xtr, ytr, Xva, yva, Xte, yte, seed):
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
    m = Seq(nf)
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
        pe = m(Xe).numpy() * ys + ym
    return float(np.sqrt(mean_squared_error(yte, pe))), float(r2_score(yte, pe))


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    X, y, lk = build_sequences(df)
    rec = {f: {"rmse": [], "r2": [], "n": []} for f in FRACS}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        lakes = np.asarray(np.unique(lk), object)
        rng.shuffle(lakes)
        nt = max(1, int(len(lakes) * 0.2))
        test = set(lakes[:nt])
        pool = lakes[nt:]
        tmask = np.array([x in test for x in lk])
        Xte, yte = X[tmask], y[tmask]
        for f in FRACS:
            k = max(1, int(len(pool) * f))
            sub = set(pool[:k])
            trm = np.array([x in sub for x in lk])
            Xa, ya = X[trm], y[trm]
            o = np.random.default_rng(seed + 100).permutation(len(Xa))
            nv = max(1, int(len(o) * VAL_FRAC))
            rmse, r2 = train_eval(Xa[o[nv:]], ya[o[nv:]], Xa[o[:nv]], ya[o[:nv]], Xte, yte, seed)
            rec[f]["rmse"].append(rmse)
            rec[f]["r2"].append(r2)
            rec[f]["n"].append(k)
        print(f"seed {seed} done")

    xs = np.array([np.mean(rec[f]["n"]) for f in FRACS])
    rm = np.array([np.mean(rec[f]["rmse"]) for f in FRACS])
    rs = np.array([np.std(rec[f]["rmse"]) for f in FRACS])
    r2m = np.array([np.mean(rec[f]["r2"]) for f in FRACS])
    r2s = np.array([np.std(rec[f]["r2"]) for f in FRACS])
    for f, x, a, b in zip(FRACS, xs, rm, r2m):
        print(f"{int(f*100):3d}%  ~{int(x):4d} lakes   RMSE {a:5.2f}   R2 {b:.3f}")

    plt.rcParams.update(
        {"figure.dpi": 150, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ax1.errorbar(xs, rm, yerr=rs, marker="o", color=TEAL, capsize=3, lw=1.6)
    ax1.set_xlabel("Training lakes")
    ax1.set_ylabel("Test RMSE (ug/L)")
    ax1.set_title("Error vs training size (lower = better)")
    ax2.errorbar(xs, r2m, yerr=r2s, marker="o", color=TEAL, capsize=3, lw=1.6)
    ax2.set_xlabel("Training lakes")
    ax2.set_ylabel("Test R^2")
    ax2.set_title("Variance explained (higher = better)")
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/learning_curve.png", bbox_inches="tight")
    print("saved results/learning_curve.png")


if __name__ == "__main__":
    main()
