import glob
import os
import tempfile
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from sklearn.metrics import mean_squared_error, r2_score

DATA = "data/tabular_features_clean.csv"
COORDS = "data/site_coords.csv"
HYDRO_ZIP = "data/HydroLAKES_points_v10_shp.zip"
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


def train(Xtr, ytr, Xva, yva, Xte, seed):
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


def morphology_by_site(sc):
    d = tempfile.mkdtemp()
    zipfile.ZipFile(HYDRO_ZIP).extractall(d)
    shp = glob.glob(d + "/**/*.shp", recursive=True)[0]
    cols = ["Pour_lat", "Pour_long", "Depth_avg", "Lake_area", "Vol_total", "Wshd_area"]
    hl = gpd.read_file(shp, columns=cols, engine="pyogrio")
    hl = hl[(hl.Pour_lat.between(20, 55)) & (hl.Pour_long.between(-130, -60))].reset_index(
        drop=True
    )
    tree = cKDTree(hl[["Pour_lat", "Pour_long"]].to_numpy())
    dist, idx = tree.query(sc[["latitude", "longitude"]].to_numpy(), k=1)
    morph = (
        hl.iloc[idx][["Depth_avg", "Lake_area", "Vol_total", "Wshd_area"]]
        .to_numpy()
        .astype(float)
        .copy()
    )
    morph[dist > 0.1] = np.nan
    print(f"HydroLAKES match: {np.mean(dist<=0.1)*100:.0f}% of sites within ~10km")
    M = pd.DataFrame(
        morph, index=sc.index, columns=["Depth_avg", "Lake_area", "Vol_total", "Wshd_area"]
    )
    for c in M.columns:
        M[c] = np.log1p(M[c].clip(lower=0))
        M[c] = M[c].fillna(M[c].median())
    return {l: M.loc[l].to_numpy(np.float32) for l in M.index}


def build(df, sc, msite):
    base = ["chl_a", "temp", "phosphorus"]
    X, y, lk = [], [], []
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
        mo = msite[lake]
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
                np.full(len(g), mo[0]),
                np.full(len(g), mo[1]),
                np.full(len(g), mo[2]),
                np.full(len(g), mo[3]),
            ]
        ).astype(np.float32)
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            X.append(F[i : i + SEQ_LEN])
            y.append(np.float32(t))
            lk.append(lake)
    return np.array(X), np.array(y, np.float32), np.array(lk, object)


def evalset(X, y, lk, cols, name):
    rm, r2, ti = [], [], []
    for s in (0, 1, 2):
        rng = np.random.default_rng(s)
        L = np.asarray(np.unique(lk), object)
        rng.shuffle(L)
        hold = set(L[: max(1, int(len(L) * 0.2))])
        tmask = np.array([x in hold for x in lk])
        Xa, ya = X[~tmask][:, :, cols], y[~tmask]
        Xe, ye = X[tmask][:, :, cols], y[tmask]
        o = np.random.default_rng(s + 100).permutation(len(Xa))
        nv = max(1, int(len(o) * VAL_FRAC))
        pe = train(Xa[o[nv:]], ya[o[nv:]], Xa[o[:nv]], ya[o[:nv]], Xe, s)
        rm.append(np.sqrt(mean_squared_error(ye, pe)))
        r2.append(r2_score(ye, pe))
        ti.append(np.mean(tier(ye) == tier(pe)))
    print(
        f"  {name:26s} RMSE {np.mean(rm):5.2f}+/-{np.std(rm):.2f}  R2 {np.mean(r2):.3f}  tier {np.mean(ti):.3f}"
    )


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    sc = pd.read_csv(COORDS).drop_duplicates("lake").set_index("lake")
    msite = morphology_by_site(sc)
    X, y, lk = build(df, sc, msite)
    print("sequences", len(X), "\nGRU, random-lake holdout:")
    evalset(X, y, lk, list(range(8)), "enriched (8 feat)")
    evalset(X, y, lk, list(range(12)), "enriched + morphology (12)")


if __name__ == "__main__":
    main()
