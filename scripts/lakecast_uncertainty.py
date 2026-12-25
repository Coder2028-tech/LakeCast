import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

DATA = "data/tabular_features_clean.csv"
SEQ_LEN, HIDDEN, MAX_EPOCHS, LR, PATIENCE, VAL_FRAC = 3, 32, 1000, 0.01, 50, 0.2
TAUS = [0.1, 0.5, 0.9]


class SeqQ(nn.Module):
    def __init__(self, nf, nq):
        super().__init__()
        self.rnn = nn.GRU(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, nq)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1, :])


def pinball(pred, yv, taus):
    loss = 0.0
    for k, tau in enumerate(taus):
        e = yv - pred[:, k]
        loss = loss + torch.mean(torch.maximum(tau * e, (tau - 1) * e))
    return loss


def build(df):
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


def run(X, y, lk, seed):
    rng = np.random.default_rng(seed)
    L = np.asarray(np.unique(lk), object)
    rng.shuffle(L)
    hold = set(L[: max(1, int(len(L) * 0.2))])
    tm = np.array([x in hold for x in lk])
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
    nrm = lambda a: ((a - mean) / std).astype(np.float32)
    ym, ys = ytr.mean(), ytr.std()
    ys = ys if ys != 0 else np.float32(1)
    Xt = torch.tensor(nrm(Xtr))
    yt = torch.tensor(((ytr - ym) / ys).astype(np.float32))
    Xvt = torch.tensor(nrm(Xv))
    yvt = torch.tensor(((yv - ym) / ys).astype(np.float32))
    Xet = torch.tensor(nrm(Xe))
    torch.manual_seed(seed)
    m = SeqQ(nf, len(TAUS))
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    best, st, since = 1e9, None, 0
    for _ in range(MAX_EPOCHS):
        m.train()
        opt.zero_grad()
        pinball(m(Xt), yt, TAUS).backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            vl = pinball(m(Xvt), yvt, TAUS).item()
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
        q = m(Xet).numpy() * ys + ym
    q = np.sort(q, axis=1)
    q10, q50, q90 = q[:, 0], q[:, 1], q[:, 2]
    cov = np.mean((ye >= q10) & (ye <= q90))
    width = np.median(q90 - q10)
    return cov, width, np.sqrt(mean_squared_error(ye, q50))


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["lake", "date"])
    X, y, lk = build(df)
    covs, widths, rmses = [], [], []
    for s in (0, 1):
        c, w, r = run(X, y, lk, s)
        covs.append(c)
        widths.append(w)
        rmses.append(r)
        print(f"seed {s} done")
    print("\nQuantile GRU (80% interval = q10..q90):")
    print(f"  coverage of 80% interval : {np.mean(covs):.3f}   (target 0.80)")
    print(f"  median interval width    : {np.mean(widths):.1f} ug/L")
    print(f"  median (q50) RMSE        : {np.mean(rmses):.2f} ug/L")


if __name__ == "__main__":
    main()
