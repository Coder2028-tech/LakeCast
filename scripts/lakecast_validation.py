import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

DATA = "data/tabular_features_clean.csv"
COORDS = "data/site_coords.csv"
SEQ_LEN, HIDDEN, MAX_EPOCHS, LR, PATIENCE, VAL_FRAC = 3, 32, 1000, 0.01, 50, 0.2
EDGES = [10, 20, 40]
TIERS = ["Safe", "Watch", "Warning", "Danger"]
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


def build(df):
    feats = ["chl_a", "temp", "phosphorus"]
    X, y, b, lk, td = [], [], [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=feats).reset_index(drop=True)
        if len(g) <= SEQ_LEN:
            continue
        em = g["chl_a"].expanding().median().to_numpy()
        arr = g[feats].to_numpy(np.float32)
        chl = g["chl_a"].to_numpy(np.float32)
        dts = g["date"].to_numpy()
        for i in range(len(g) - SEQ_LEN):
            t = chl[i + SEQ_LEN]
            if np.isnan(t):
                continue
            X.append(arr[i : i + SEQ_LEN])
            y.append(np.float32(t))
            b.append(np.float32(em[i + SEQ_LEN - 1]))
            lk.append(lake)
            td.append(dts[i + SEQ_LEN])
    return (
        np.array(X),
        np.array(y, np.float32),
        np.array(b, np.float32),
        np.array(lk, object),
        np.array(td),
    )


def evalsplit(name, X, y, b, te_mask, seeds=(0, 1, 2)):
    tr = ~te_mask
    Xte, yte, bte = X[te_mask], y[te_mask], b[te_mask]
    persist = X[te_mask][:, -1, 0]
    rmses, r2s, preds = [], [], []
    for s in seeds:
        idx = np.where(tr)[0]
        o = np.random.default_rng(s).permutation(len(idx))
        nv = max(1, int(len(o) * VAL_FRAC))
        pe = train(X[idx[o[nv:]]], y[idx[o[nv:]]], X[idx[o[:nv]]], y[idx[o[:nv]]], Xte, s)
        rmses.append(np.sqrt(mean_squared_error(yte, pe)))
        r2s.append(r2_score(yte, pe))
        preds.append(pe)
    pe = np.mean(preds, 0)
    print(f"\n=== {name} (n_test={te_mask.sum()}) ===")
    print(
        f"  GRU          RMSE {np.mean(rmses):5.2f}+/-{np.std(rmses):.2f}  R2 {np.mean(r2s):.3f}  tier {np.mean(tier(yte)==tier(pe)):.3f}"
    )
    print(
        f"  persistence  RMSE {np.sqrt(mean_squared_error(yte,persist)):5.2f}  tier {np.mean(tier(yte)==tier(persist)):.3f}"
    )
    print(
        f"  per-lake med RMSE {np.sqrt(mean_squared_error(yte,bte)):5.2f}  tier {np.mean(tier(yte)==tier(bte)):.3f}"
    )
    return yte, pe


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    X, y, b, lk, td = build(df)
    print("sequences", len(X))

    rng = np.random.default_rng(0)
    L = np.asarray(np.unique(lk), object)
    rng.shuffle(L)
    hold = set(L[: max(1, int(len(L) * 0.2))])
    rand_mask = np.array([x in hold for x in lk])
    evalsplit("RANDOM lake holdout (reference)", X, y, b, rand_mask)

    temp_mask = td >= np.datetime64("2023-01-01")
    yte, pe = evalsplit("TEMPORAL split (train <2023, test >=2023)", X, y, b, temp_mask)

    # risk-tier metrics on the temporal test set
    tt, tp = tier(yte), tier(pe)
    K = 4
    cm = np.zeros((K, K), int)
    for a, c in zip(tt, tp):
        cm[a, c] += 1
    print("\nRisk-tier confusion (rows=true, cols=pred):")
    print("            " + "".join(f"{t[:4]:>8}" for t in TIERS))
    for i, t in enumerate(TIERS):
        print(f"  {t:8s}" + "".join(f"{cm[i,j]:8d}" for j in range(K)))
    print("\n  tier       precision  recall   n")
    for i, t in enumerate(TIERS):
        prec = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0
        rec = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() else 0
        print(f"  {t:8s}   {prec:7.2f}  {rec:7.2f}  {cm[i,:].sum():5d}")
    warn, warn_pred = tt >= 2, tp >= 2
    print(f"\n  Warning-or-Danger recall: {(warn&warn_pred).sum()/warn.sum():.2f}")
    print(f"  Warning-or-Danger precision: {(warn&warn_pred).sum()/max(1,warn_pred.sum()):.2f}")

    # spatial leave-one-region-out CV
    sc = pd.read_csv(COORDS).drop_duplicates("lake").set_index("lake")
    ulk = np.array([l for l in np.unique(lk) if l in sc.index], object)
    coords = sc.loc[ulk, ["latitude", "longitude"]].to_numpy(float)
    km = KMeans(n_clusters=5, random_state=0, n_init=10).fit(StandardScaler().fit_transform(coords))
    reg = {l: int(r) for l, r in zip(ulk, km.labels_)}
    seqreg = np.array([reg.get(l, -1) for l in lk])
    keep = seqreg >= 0
    Xk, yk, rk = X[keep], y[keep], seqreg[keep]
    print("\nLeave-one-region-out spatial CV (GRU):")
    rmses = []
    for r in range(5):
        te = rk == r
        if te.sum() < 50:
            continue
        idx = np.where(~te)[0]
        o = np.random.default_rng(0).permutation(len(idx))
        nv = max(1, int(len(o) * VAL_FRAC))
        pe = train(Xk[idx[o[nv:]]], yk[idx[o[nv:]]], Xk[idx[o[:nv]]], yk[idx[o[:nv]]], Xk[te], 0)
        rm = np.sqrt(mean_squared_error(yk[te], pe))
        rmses.append(rm)
        print(
            f"  hold out region {r} (n={te.sum():5d})  RMSE {rm:5.2f}  R2 {r2_score(yk[te],pe):.3f}"
        )
    print(f"  mean spatial-CV RMSE {np.mean(rmses):.2f} +/- {np.std(rmses):.2f}")


if __name__ == "__main__":
    main()
