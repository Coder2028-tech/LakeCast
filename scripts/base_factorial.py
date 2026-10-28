import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

DATA_PATH = "data/tabular_features_clean.csv"
RESULTS_OUT = "results/base_factorial.json"

SEEDS = [0, 1, 2, 3, 4]
SEQ_LEN = 3
HIDDEN = 32
MAX_EPOCHS = 1000
LR = 0.01
PATIENCE = 50
VAL_FRAC = 0.2

def prep_representation(df, rep):
    df = df.sort_values(["lake", "date"]).copy()
    df["log_chl"] = np.log1p(df["chl_a"])
    df["log_phos"] = np.log1p(df["phosphorus"])
    if rep == "raw":
        return df, "chl_a", "phosphorus", "none", None
    if rep == "log":
        return df, "log_chl", "log_phos", "log", None
    if rep == "anomaly":
        df["chl_base"] = (df.groupby("lake")["log_chl"]
                            .apply(lambda s: s.shift(1).expanding().median())
                            .reset_index(level=0, drop=True))
        df["chl_base"] = df["chl_base"].fillna(df["log_chl"].shift(1).expanding().median())
        df["phos_base"] = (df.groupby("lake")["log_phos"]
                             .apply(lambda s: s.shift(1).expanding().median())
                             .reset_index(level=0, drop=True))
        df["phos_base"] = df["phos_base"].fillna(df["log_phos"].shift(1).expanding().median())
        df["chl_anom"] = df["log_chl"] - df["chl_base"]
        df["phos_anom"] = df["log_phos"] - df["phos_base"]
        return df, "chl_anom", "phos_anom", "anomaly", "chl_base"
    raise ValueError(rep)


def back(pred, y, base, t):
    if t == "none":
        return pred, y
    if t == "log":
        return np.expm1(pred), np.expm1(y)
    return np.expm1(pred + base), np.expm1(y + base)


def rf_rmse(df, chl, phos, trans, base_col, seed):
    d = df.copy()
    for lag in (1, 2):
        d[f"chl_lag{lag}"] = d.groupby("lake")[chl].shift(lag)
        d[f"temp_lag{lag}"] = d.groupby("lake")["temp"].shift(lag)
    d["target"] = d.groupby("lake")[chl].shift(-1)
    if base_col:
        d["target_base"] = d.groupby("lake")[base_col].shift(-1)
    feats = ["chl_lag1", "chl_lag2", "temp_lag1", "temp_lag2", phos]
    need = feats + ["target"] + (["target_base"] if base_col else [])
    d = d.dropna(subset=need)
    rng = np.random.default_rng(seed)
    lakes = np.asarray(d["lake"].unique(), dtype=object); rng.shuffle(lakes)
    nt = max(1, int(len(lakes) * 0.2)); tl = set(lakes[:nt])
    te = d[d["lake"].isin(tl)]; tr = d[~d["lake"].isin(tl)]
    ba = te["target_base"].to_numpy() if base_col else None
    m = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed)
    m.fit(tr[feats], tr["target"])
    p = m.predict(te[feats])
    pr, yr = back(p, te["target"].to_numpy(), ba, trans)
    return float(np.sqrt(mean_squared_error(yr, pr)))


class Seq(nn.Module):
    def __init__(self, nf, kind):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        o, _ = self.rnn(x); return self.head(o[:, -1, :]).squeeze(-1)


def seq_rmse(df, chl, phos, trans, base_col, kind, seed):
    feats = [chl, "temp", phos]
    need = feats + ([base_col] if base_col else [])
    X, y, lk, bs = [], [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=need).reset_index(drop=True)
        for i in range(len(g) - SEQ_LEN):
            t = g.loc[i + SEQ_LEN, chl]
            if pd.isna(t):
                continue
            X.append(g.loc[i:i+SEQ_LEN-1, feats].to_numpy(dtype=np.float32))
            y.append(np.float32(t)); lk.append(lake)
            bs.append(np.float32(g.loc[i+SEQ_LEN, base_col]) if base_col else 0.0)
    X = np.array(X); y = np.array(y); lk = np.array(lk, dtype=object); bs = np.array(bs, dtype=np.float32)

    rng = np.random.default_rng(seed)
    lakes = np.asarray(np.unique(lk), dtype=object); rng.shuffle(lakes)
    nt = max(1, int(len(lakes) * 0.2)); tl = set(lakes[:nt])
    tm = np.array([x in tl for x in lk])
    Xtr_all, ytr_all, bte = X[~tm], y[~tm], bs[tm]
    Xte, yte = X[tm], y[tm]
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
    pr, yr = back(p, yte, bte, trans)
    return float(np.sqrt(mean_squared_error(yr, pr)))


def main():
    raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Full data: {len(raw)} rows, {raw['lake'].nunique()} lakes\n")

    cell = {}   
    for rep in ("raw", "log", "anomaly"):
        df, chl, phos, trans, base_col = prep_representation(raw, rep)
        for arch in ("rf", "lstm", "gru"):
            vals = []
            for s in SEEDS:
                if arch == "rf":
                    vals.append(rf_rmse(df, chl, phos, trans, base_col, s))
                else:
                    vals.append(seq_rmse(df, chl, phos, trans, base_col, arch, s))
            vals = np.array(vals)
            cell[(arch, rep)] = vals
            print(f"{arch+'_'+rep:14s}  RMSE {vals.mean():6.2f} ± {vals.std():.2f}")

    archs = ("rf", "lstm", "gru"); reps = ("raw", "log", "anomaly")
    arch_marg = {a: np.mean([cell[(a, r)].mean() for r in reps]) for a in archs}
    rep_marg = {r: np.mean([cell[(a, r)].mean() for a in archs]) for r in reps}
    arch_range = max(arch_marg.values()) - min(arch_marg.values())
    rep_range = max(rep_marg.values()) - min(rep_marg.values())

    print("\n--- MARGINAL EFFECTS (avg RMSE, real ug/L) ---")
    print("architecture:", {a: round(v, 2) for a, v in arch_marg.items()},
          f" range={arch_range:.2f}")
    print("representation:", {r: round(v, 2) for r, v in rep_marg.items()},
          f" range={rep_range:.2f}")
    winner = "ARCHITECTURE" if arch_range > rep_range else "REPRESENTATION"
    print(f"\n>>> {winner} moves RMSE more "
          f"(arch range {arch_range:.2f} vs rep range {rep_range:.2f})")

    out = {f"{a}_{r}": {"mean": float(cell[(a, r)].mean()),
                        "std": float(cell[(a, r)].std()),
                        "seeds": cell[(a, r)].tolist()}
           for a in archs for r in reps}
    out["marginals"] = {"architecture": {a: float(v) for a, v in arch_marg.items()},
                        "representation": {r: float(v) for r, v in rep_marg.items()},
                        "arch_range": float(arch_range), "rep_range": float(rep_range),
                        "winner": winner}
    with open(RESULTS_OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {RESULTS_OUT}")


if __name__ == "__main__":
    main()