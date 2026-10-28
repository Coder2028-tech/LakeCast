import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

DATA_PATH = "data/tabular_features_clean.csv"
WEATHER_PATH = "data/nldas_features.csv"
RESULTS_OUT = "results/weather_factorial.json"

WEATHER = ["nldas_tair", "nldas_precip", "nldas_swdown", "nldas_wind"]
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
        gchl = df["log_chl"].shift(1).expanding().median()
        df["chl_base"] = df["chl_base"].fillna(gchl)
        df["phos_base"] = (df.groupby("lake")["log_phos"]
                             .apply(lambda s: s.shift(1).expanding().median())
                             .reset_index(level=0, drop=True))
        gph = df["log_phos"].shift(1).expanding().median()
        df["phos_base"] = df["phos_base"].fillna(gph)
        df["chl_anom"] = df["log_chl"] - df["chl_base"]
        df["phos_anom"] = df["log_phos"] - df["phos_base"]
        return df, "chl_anom", "phos_anom", "anomaly", "chl_base"
    raise ValueError(rep)


def back_transform(pred, y, base, transform):
    if transform == "none":
        return pred, y
    if transform == "log":
        return np.expm1(pred), np.expm1(y)
    if transform == "anomaly":
        return np.expm1(pred + base), np.expm1(y + base)


def rf_delta(df, chl_col, phos_col, transform, base_col, seed):
    d = df.copy()
    for lag in (1, 2):
        d[f"chl_lag{lag}"] = d.groupby("lake")[chl_col].shift(lag)
        d[f"temp_lag{lag}"] = d.groupby("lake")["temp"].shift(lag)
    d["target"] = d.groupby("lake")[chl_col].shift(-1)
    if base_col:
        d["target_base"] = d.groupby("lake")[base_col].shift(-1)
    base_feats = ["chl_lag1", "chl_lag2", "temp_lag1", "temp_lag2", phos_col]
    need = base_feats + WEATHER + ["target"] + (["target_base"] if base_col else [])
    d = d.dropna(subset=need)

    rng = np.random.default_rng(seed)
    lakes = np.asarray(d["lake"].unique(), dtype=object); rng.shuffle(lakes)
    nt = max(1, int(len(lakes) * 0.2)); test_lakes = set(lakes[:nt])
    te = d[d["lake"].isin(test_lakes)]; tr = d[~d["lake"].isin(test_lakes)]
    base_arr = te["target_base"].to_numpy() if base_col else None

    def run(feats):
        m = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed)
        m.fit(tr[feats], tr["target"])
        p = m.predict(te[feats])
        pr, yr = back_transform(p, te["target"].to_numpy(), base_arr, transform)
        return float(np.sqrt(mean_squared_error(yr, pr)))

    return run(base_feats), run(base_feats + WEATHER)

class Seq(nn.Module):
    def __init__(self, nf, kind):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(nf, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        o, _ = self.rnn(x); return self.head(o[:, -1, :]).squeeze(-1)


def build_seq(df, feat_cols, chl_col, base_col):
    need = feat_cols + ([base_col] if base_col else [])
    X, y, lk, bs = [], [], [], []
    for lake, g in df.groupby("lake"):
        g = g.sort_values("date").dropna(subset=need).reset_index(drop=True)
        for i in range(len(g) - SEQ_LEN):
            t = g.loc[i + SEQ_LEN, chl_col]
            if pd.isna(t):
                continue
            X.append(g.loc[i:i+SEQ_LEN-1, feat_cols].to_numpy(dtype=np.float32))
            y.append(np.float32(t)); lk.append(lake)
            bs.append(np.float32(g.loc[i+SEQ_LEN, base_col]) if base_col else 0.0)
    return np.array(X), np.array(y), np.array(lk, dtype=object), np.array(bs, dtype=np.float32)


def train_seq(kind, Xtr, ytr, Xva, yva, Xte, nf, seed):
    mean = Xtr.reshape(-1, nf).mean(0); std = Xtr.reshape(-1, nf).std(0); std[std == 0] = 1
    nrm = lambda a: (a - mean) / std
    ym, ys = ytr.mean(), ytr.std(); ys = ys if ys != 0 else 1.0
    Xt = torch.tensor(nrm(Xtr)); yt = torch.tensor((ytr - ym) / ys)
    Xv = torch.tensor(nrm(Xva)); yv = torch.tensor((yva - ym) / ys)
    Xe = torch.tensor(nrm(Xte))
    torch.manual_seed(seed)
    m = Seq(nf, kind); opt = torch.optim.Adam(m.parameters(), lr=LR); lf = nn.MSELoss()
    best, bs_state, since = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        m.train(); opt.zero_grad(); l = lf(m(Xt), yt); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lf(m(Xv), yv).item()
        if vl < best - 1e-5:
            best, since = vl, 0; bs_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            since += 1
        if since >= PATIENCE:
            break
    if bs_state:
        m.load_state_dict(bs_state)
    m.eval()
    with torch.no_grad():
        return m(Xe).numpy() * ys + ym


def seq_delta(df, chl_col, phos_col, transform, base_col, kind, seed):
    base_feats = [chl_col, "temp", phos_col]
    all_feats = base_feats + WEATHER
    X, y, lk, bs = build_seq(df, all_feats, chl_col, base_col)
    rng = np.random.default_rng(seed)
    lakes = np.asarray(np.unique(lk), dtype=object); rng.shuffle(lakes)
    nt = max(1, int(len(lakes) * 0.2)); test_lakes = set(lakes[:nt])
    tm = np.array([x in test_lakes for x in lk])
    Xtr_all, ytr_all, bs_all = X[~tm], y[~tm], bs[~tm]
    Xte, yte, bte = X[tm], y[tm], bs[tm]
    r2 = np.random.default_rng(seed); order = r2.permutation(len(Xtr_all))
    nv = max(1, int(len(order) * VAL_FRAC)); vi, ti = order[:nv], order[nv:]

    nb = len(base_feats)
    def run(sl, nf):
        p = train_seq(kind, Xtr_all[ti][:, :, sl], ytr_all[ti],
                      Xtr_all[vi][:, :, sl], ytr_all[vi], Xte[:, :, sl], nf, seed)
        pr, yr = back_transform(p, yte, bte, transform)
        return float(np.sqrt(mean_squared_error(yr, pr)))
    return run(slice(0, nb), nb), run(slice(0, len(all_feats)), len(all_feats))


def main():
    raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
    w = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
    merged = raw.merge(w, on=["lake", "date"], how="inner")
    print(f"Weather-covered rows: {len(merged)}\n")

    out = {}
    for rep in ("raw", "log", "anomaly"):
        df, chl_c, phos_c, trans, base_c = prep_representation(merged, rep)
        for arch in ("rf", "lstm", "gru"):
            b_list, w_list = [], []
            for s in SEEDS:
                if arch == "rf":
                    rb, rw = rf_delta(df, chl_c, phos_c, trans, base_c, s)
                else:
                    rb, rw = seq_delta(df, chl_c, phos_c, trans, base_c, arch, s)
                b_list.append(rb); w_list.append(rw)
            b = np.array(b_list); wv = np.array(w_list); dlt = b - wv
            key = f"{arch}_{rep}"
            out[key] = {"base_mean": float(b.mean()), "base_std": float(b.std()),
                        "weather_mean": float(wv.mean()), "weather_std": float(wv.std()),
                        "delta_mean": float(dlt.mean()), "delta_std": float(dlt.std()),
                        "pct": float(100 * dlt.mean() / b.mean())}
            print(f"{key:14s}  base {b.mean():6.2f}±{b.std():.2f}  "
                  f"weather {wv.mean():6.2f}±{wv.std():.2f}  "
                  f"Δ {dlt.mean():+.2f}±{dlt.std():.2f} ({100*dlt.mean()/b.mean():+.1f}%)")

    with open(RESULTS_OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {RESULTS_OUT}")
    print("\nRead: a real weather effect = consistent positive Δ with SMALL std.")
    print("Noise = Δ near zero or std larger than the mean.")


if __name__ == "__main__":
    main()