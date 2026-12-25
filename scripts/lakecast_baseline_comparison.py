from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA = "data/tabular_features_clean.csv"
COORDS = "data/site_coords.csv"
SEQ_LEN, HIDDEN, MAX_EPOCHS, LR, PATIENCE, VAL_FRAC = 3, 32, 1000, 0.01, 50, 0.2
EDGES = [10, 20, 40]
tier = lambda v: np.digitize(np.asarray(v, float), EDGES)


class Seq(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.rnn = nn.GRU(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1, :]).squeeze(-1)


def train_gru(Xtr, ytr, Xva, yva, Xte, seed):
    nf = Xtr.shape[2]
    mean = Xtr.reshape(-1, nf).mean(0)
    std = Xtr.reshape(-1, nf).std(0)
    std[std == 0] = 1
    nrm = lambda a: ((a - mean) / std).astype(np.float32)
    ym, ys = ytr.mean(), ytr.std()
    ys = ys if ys != 0 else np.float32(1)
    Xt = torch.tensor(nrm(Xtr))
    yt = torch.tensor(((ytr - ym) / ys).astype(np.float32))
    Xv = torch.tensor(nrm(Xva))
    yv = torch.tensor(((yva - ym) / ys).astype(np.float32))
    Xe = torch.tensor(nrm(Xte))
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
        return m(Xe).numpy() * ys + ym


def build(df, sc):
    base = ["chl_a", "temp", "phosphorus"]
    Xs, flat, y, seas, bmed, lk = [], [], [], [], [], []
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
        gap = np.log1p(g["date"].diff().dt.days.fillna(0).to_numpy())
        em = g["chl_a"].expanding().median().to_numpy()
        F = np.column_stack(
            [
                g["chl_a"],
                g["temp"],
                g["phosphorus"],
                np.sin(2 * np.pi * mon / 12),
                np.cos(2 * np.pi * mon / 12),
                gap,
                np.full(len(g), lat),
                np.full(len(g), lon),
            ]
        ).astype(np.float32)
        hist = defaultdict(list)
        sea = np.empty(len(g))
        for j in range(len(g)):
            sea[j] = (
                np.median(hist[mon[j]])
                if hist[mon[j]]
                else (np.median(chl[:j]) if j > 0 else chl[j])
            )
            hist[mon[j]].append(chl[j])
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            Xs.append(F[i : i + SEQ_LEN])
            flat.append(F[i : i + SEQ_LEN].ravel())
            y.append(np.float32(t))
            seas.append(np.float32(sea[i + SEQ_LEN]))
            bmed.append(np.float32(em[i + SEQ_LEN - 1]))
            lk.append(lake)
    return (
        np.array(Xs),
        np.array(flat, np.float32),
        np.array(y, np.float32),
        np.array(seas, np.float32),
        np.array(bmed, np.float32),
        np.array(lk, object),
    )


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    sc = pd.read_csv(COORDS).drop_duplicates("lake").set_index("lake")
    Xs, flat, y, seas, bmed, lk = build(df, sc)
    print("sequences", len(Xs))
    agg = defaultdict(list)
    mt = lambda n, ye, pe: agg[n].append(
        (np.sqrt(mean_squared_error(ye, pe)), r2_score(ye, pe), np.mean(tier(ye) == tier(pe)))
    )
    for s in (0, 1, 2):
        rng = np.random.default_rng(s)
        L = np.asarray(np.unique(lk), object)
        rng.shuffle(L)
        hold = set(L[: max(1, int(len(L) * 0.2))])
        tm = np.array([x in hold for x in lk])
        ye = y[tm]
        mt("persistence", ye, Xs[tm][:, -1, 0])
        mt("per-lake median", ye, bmed[tm])
        mt("seasonal climatology", ye, seas[tm])
        gb = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_depth=6,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=s,
        ).fit(flat[~tm], y[~tm])
        mt("gradient-boosted trees", ye, gb.predict(flat[tm]))
        idx = np.where(~tm)[0]
        o = np.random.default_rng(s + 100).permutation(len(idx))
        nv = max(1, int(len(o) * VAL_FRAC))
        mt(
            "GRU (enriched)",
            ye,
            train_gru(Xs[idx[o[nv:]]], y[idx[o[nv:]]], Xs[idx[o[:nv]]], y[idx[o[:nv]]], Xs[tm], s),
        )
        print(f"seed {s} done")
    print(f"\n{'method':24s}{'RMSE':>8s}{'R2':>8s}{'tier':>8s}")
    for k in [
        "persistence",
        "per-lake median",
        "seasonal climatology",
        "gradient-boosted trees",
        "GRU (enriched)",
    ]:
        r, r2, t = np.array(agg[k]).mean(0)
        print(f"{k:24s}{r:8.2f}{r2:8.3f}{t:8.3f}")


if __name__ == "__main__":
    main()
