import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

DATA = "data/tabular_features_clean.csv"
SEQ_LEN, HIDDEN, MAX_EPOCHS, LR, PATIENCE, VAL_FRAC = 3, 32, 1000, 0.01, 50, 0.2
TEAL, RUST, GREY = "#2a7f7a", "#b4531f", "#8a8a8a"


class Seq(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.rnn = nn.GRU(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1, :]).squeeze(-1)


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    feats = ["chl_a", "temp", "phosphorus"]
    X, y, lk = [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=feats).reset_index(drop=True)
        if len(g) <= SEQ_LEN:
            continue
        a = g[feats].to_numpy(np.float32)
        chl = g["chl_a"].to_numpy(np.float32)
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            X.append(a[i : i + SEQ_LEN])
            y.append(np.float32(t))
            lk.append(lake)
    X = np.array(X)
    y = np.array(y, np.float32)
    lk = np.array(lk, object)

    seed = 0
    rng = np.random.default_rng(seed)
    lakes = np.asarray(np.unique(lk), object)
    rng.shuffle(lakes)
    nt = max(1, int(len(lakes) * 0.2))
    test = set(lakes[:nt])
    tm = np.array([x in test for x in lk])
    Xa, ya = X[~tm], y[~tm]
    Xe, ye = X[tm], y[tm]
    o = np.random.default_rng(seed + 100).permutation(len(Xa))
    nv = max(1, int(len(o) * VAL_FRAC))
    Xtr, ytr = Xa[o[nv:]], ya[o[nv:]]
    Xv, yv = Xa[o[:nv]], ya[o[:nv]]
    nf = 3
    mean = Xtr.reshape(-1, nf).mean(0)
    std = Xtr.reshape(-1, nf).std(0)
    std[std == 0] = 1
    nrm = lambda A: ((A - mean) / std).astype(np.float32)
    ym, ys = ytr.mean(), ytr.std()
    ys = ys if ys != 0 else np.float32(1.0)
    Xt = torch.tensor(nrm(Xtr))
    yt = torch.tensor(((ytr - ym) / ys).astype(np.float32))
    Xvt = torch.tensor(nrm(Xv))
    yvt = torch.tensor(((yv - ym) / ys).astype(np.float32))
    Xet = torch.tensor(nrm(Xe))
    torch.manual_seed(seed)
    m = Seq(nf)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    lf = nn.MSELoss()
    best, st, since = 1e9, None, 0
    for _ in range(MAX_EPOCHS):
        m.train()
        opt.zero_grad()
        lf(m(Xt), yt).backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            vl = lf(m(Xvt), yvt).item()
        if vl < best - 1e-5:
            best, since = vl, 0
            st = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            since += 1
        if since >= PATIENCE:
            break
    m.load_state_dict(st)
    m.eval()
    with torch.no_grad():
        pe = m(Xet).numpy() * ys + ym
    ae = np.abs(pe - ye)
    se = (pe - ye) ** 2

    print("target percentiles:", np.round(np.percentile(ye, [50, 90, 95, 99, 100]), 1))
    print(
        f"overall RMSE {np.sqrt(se.mean()):.2f}  MAE {ae.mean():.2f}  median |err| {np.median(ae):.2f}"
    )
    bins = [(0, 10), (10, 20), (20, 40), (40, 100), (100, 1e9)]
    labels, rmse, mae, n = [], [], [], []
    for lo, hi in bins:
        msk = (ye >= lo) & (ye < hi)
        k = int(msk.sum())
        labels.append(f"{lo:g}-{'+' if hi > 1e8 else int(hi)}")
        rmse.append(float(np.sqrt(se[msk].mean())))
        mae.append(float(ae[msk].mean()))
        n.append(k)
        print(f"  chl {labels[-1]:>7}  n={k:5d}  RMSE {rmse[-1]:6.2f}  MAE {mae[-1]:6.2f}")
    rmse = np.array(rmse)
    n = np.array(n)
    share = 100 * (n * rmse**2) / (n * rmse**2).sum()
    for lo in (0.01, 0.05):
        k = max(1, int(len(ye) * lo))
        oi = np.argsort(ye)[::-1]
        print(f"top {int(lo*100)}% blooms: {100*se[oi][:k].sum()/se.sum():.0f}% of squared error")

    plt.rcParams.update(
        {"figure.dpi": 150, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    x = np.arange(len(labels))
    disp = [l.replace("-100", "-100").replace("100-+", ">100") for l in labels]
    disp = ["0-10", "10-20", "20-40", "40-100", ">100"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ax1.plot(x, rmse, "o-", color=TEAL, lw=1.6, label="RMSE")
    ax1.plot(x, mae, "s--", color=GREY, lw=1.6, label="MAE")
    ax1.set_yscale("log")
    ax1.set_yticks([10, 20, 50, 100])
    ax1.set_yticklabels(["10", "20", "50", "100"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(disp)
    ax1.set_xlabel("Actual bloom size (ug/L)")
    ax1.set_ylabel("Error (ug/L)")
    ax1.set_title("Error grows with bloom size")
    ax1.legend(frameon=False)
    cols = [TEAL] * (len(labels) - 1) + [RUST]
    ax2.bar(x, share, color=cols)
    ax2.set_xticks(x)
    ax2.set_xticklabels(disp)
    ax2.set_xlabel("Actual bloom size (ug/L)")
    ax2.set_ylabel("Share of total error (%)")
    ax2.set_title("Rare large blooms dominate error")
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/error_by_bloom_size.png", bbox_inches="tight")
    print("saved results/error_by_bloom_size.png")


if __name__ == "__main__":
    main()
