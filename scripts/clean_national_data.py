from __future__ import annotations
 
from pathlib import Path
import pandas as pd
import numpy as np
 
IN_PATH = "data/tabular_features.csv"
OUT_PATH = "data/tabular_features_clean.csv"
CHL_MAX = 1500.0
TEMP_MIN, TEMP_MAX = 0.0, 40.0
PHOS_MAX = 5.0
 
 
def clean():
    df = pd.read_csv(IN_PATH, parse_dates=["date"])
    n0 = len(df)
    print(f"loaded {n0} rows")
 
    for col in ["chl_a", "temp", "phosphorus"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
 
    bad_chl = df["chl_a"].notna() & ((df["chl_a"] <= 0) | (df["chl_a"] > CHL_MAX))
    df.loc[bad_chl, "chl_a"] = np.nan
    print(f"chl_a: nulled {int(bad_chl.sum())} impossible values")
 
    bad_temp = df["temp"].notna() & ((df["temp"] < TEMP_MIN) | (df["temp"] > TEMP_MAX))
    df.loc[bad_temp, "temp"] = np.nan
    print(f"temp: nulled {int(bad_temp.sum())} impossible values")
 
    bad_phos = df["phosphorus"].notna() & ((df["phosphorus"] <= 0) | (df["phosphorus"] > PHOS_MAX))
    df.loc[bad_phos, "phosphorus"] = np.nan
    print(f"phosphorus: nulled {int(bad_phos.sum())} impossible values")
 
    before = len(df)
    df = df.dropna(subset=["chl_a", "temp", "phosphorus"], how="all").reset_index(drop=True)
    print(f"dropped {before - len(df)} fully-empty rows")
 
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
 
    print(f"\nsaved {len(df)} rows -> {OUT_PATH}")
    print("\nclean distributions:")
    for col in ["chl_a", "temp", "phosphorus"]:
        s = df[col].dropna()
        if len(s):
            print(f"  {col}: n={len(s)}, min={s.min():.4g}, median={s.median():.4g}, "
                  f"p99={s.quantile(.99):.4g}, max={s.max():.4g}")
    print("\nnon-null chl_a (your target):", int(df["chl_a"].notna().sum()))
 
 
if __name__ == "__main__":
    clean()