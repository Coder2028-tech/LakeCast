from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tabular_features_clean.csv"
COORDS = ROOT / "data" / "site_coords.csv"
OUT = ROOT / "results" / "skill_vs_leadgap.png"

SEQ_LEN, HIDDEN, MAX_EPOCHS, LR, PATIENCE, VAL_FRAC = 3, 32, 1000, 0.01, 50, 0.2


class Seq(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.rnn = nn.GRU(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1, :]).squeeze(-1)


def predict(Xf, yf, Xe, seed):
    nf = Xf.shape[2]
    mean = Xf.reshape(-1, nf).mean(0)
    std = Xf.reshape(-1, nf).std(0)
    std[std == 0] = 1
    nrm = lambda a: ((a - mean) / std).astype(np.float32)
    ym, ys = yf.mean(), yf.std()
    ys = ys if ys != 0 else np.float32(1)
    o = np.random.default_rng(seed + 100).permutation(len(Xf))
    nv = max(1, int(len(o) * VAL_FRAC))
    vi, ti = o[:nv], o[nv:]
    Xt = torch.tensor(nrm(Xf[ti]))
    yt = torch.tensor(((yf[ti] - ym) / ys).astype(np.float32))
    Xv = torch.tensor(nrm(Xf[vi]))
    yv = torch.tensor(((yf[vi] - ym) / ys).astype(np.float32))
    Xee = torch.tensor(nrm(Xe))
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
            vl = lf(m(Xv), yv).item()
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
        return m(Xee).numpy() * ys + ym


def build(df, sc):
    base = ["chl_a", "temp", "phosphorus"]
    X, y, lk, gap = [], [], [], []
    for lake, g in df.groupby("lake"):
        if lake not in sc.index:
            continue
        lat, lon = float(sc.loc[lake, "latitude"]), float(sc.loc[lake, "longitude"])
        if not (-130 < lon < -60 and 20 < lat < 55):
            continue
        g = g.sort_values("date").dropna(subset=base).reset_index(drop=True)
        if len(g) <= SEQ_LEN:
            continue
        mon = g["date"].dt.month.to_numpy()
        chl = g["chl_a"].to_numpy(np.float32)
        dts = g["date"].values.astype("int64")
        gp = np.log1p(g["date"].diff().dt.days.fillna(0).to_numpy())
        F = np.column_stack(
            [
                g["chl_a"],
                g["temp"],
                g["phosphorus"],
                np.sin(2 * np.pi * mon / 12),
                np.cos(2 * np.pi * mon / 12),
                gp,
                np.full(len(g), lat),
                np.full(len(g), lon),
            ]
        ).astype(np.float32)
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            X.append(F[i : i + SEQ_LEN])
            y.append(np.float32(t))
            lk.append(lake)
            gap.append(int((dts[i + SEQ_LEN] - dts[i + SEQ_LEN - 1]) / np.timedelta64(1, "D")))
    return np.array(X), np.array(y, np.float32), np.array(lk, object), np.array(gap)


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    sc = pd.read_csv(COORDS).drop_duplicates("lake").set_index("lake")
    X, y, lk, gap = build(df, sc)

    Y, P, G = [], [], []
    for s in (0, 1, 2):
        rng = np.random.default_rng(s)
        L = np.asarray(np.unique(lk), object)
        rng.shuffle(L)
        hold = set(L[: max(1, int(len(L) * 0.2))])
        tm = np.array([x in hold for x in lk])
        p = predict(X[~tm], y[~tm], X[tm], s)
        Y.append(y[tm])
        P.append(p)
        G.append(gap[tm])
    Y = np.concatenate(Y)
    P = np.concatenate(P)
    G = np.concatenate(G)

    edges = [0, 7, 14, 30, 60, 120, 365]
    labels = ["<1 wk", "1-2 wk", "2-4 wk", "1-2 mo", "2-4 mo", ">4 mo"]
    xs = np.arange(len(labels))
    r2m, lo, hi = [], [], []
    rng = np.random.default_rng(0)
    for j in range(len(labels)):
        m = (G >= edges[j]) & (G < edges[j + 1])
        yy, pp = Y[m], P[m]
        r2m.append(r2_score(yy, pp))
        bs = [
            r2_score(yy[i], pp[i]) for i in (rng.integers(0, len(yy), len(yy)) for _ in range(2000))
        ]
        lo.append(np.percentile(bs, 2.5))
        hi.append(np.percentile(bs, 97.5))
    r2m, lo, hi = map(np.array, (r2m, lo, hi))

    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "sans-serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    teal = "#2A7F7A"
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    ax.axhline(0, ls="--", lw=0.9, color="#9a9a9a", zorder=1)
    ax.errorbar(
        xs,
        r2m,
        yerr=[r2m - lo, hi - r2m],
        fmt="o-",
        color=teal,
        ecolor=teal,
        elinewidth=1.2,
        capsize=3,
        ms=6,
        lw=1.8,
        zorder=3,
    )
    ax.text(
        2.55,
        0.055,
        "no skill (predict the mean)",
        ha="left",
        va="bottom",
        color="#6B6B6B",
        fontsize=9,
    )
    ax.text(0.0, 0.78, "higher = better", color="#8a8a8a", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("R$^2$  (held-out lakes)")
    ax.set_xlabel("Time until the next reading")
    ax.set_ylim(-0.3, 0.8)
    ax.set_title("Skill fades as the wait to the next reading grows", fontsize=11)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=400, bbox_inches="tight")
    print("saved", OUT)
    for j in range(len(labels)):
        print(f"  {labels[j]:6s} R2 {r2m[j]:+.3f} [{lo[j]:+.3f}, {hi[j]:+.3f}]")


if __name__ == "__main__":
    main()
