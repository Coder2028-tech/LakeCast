import json
import itertools
import numpy as np
import pandas as pd

import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm

RESULTS_IN = "results/base_factorial.json"


def load_long(path):
    d = json.load(open(path))
    rows = []
    for key, v in d.items():
        if key == "marginals" or "seeds" not in v:
            continue
        arch, rep = key.split("_", 1)
        for i, rmse in enumerate(v["seeds"]):
            rows.append({"architecture": arch, "representation": rep,
                         "seed": i, "rmse": rmse})
    return pd.DataFrame(rows)


def partial_eta_sq(aov):
    ss_resid = aov.loc["Residual", "sum_sq"]
    out = {}
    for row in aov.index:
        if row == "Residual":
            continue
        ss = aov.loc[row, "sum_sq"]
        out[row] = ss / (ss + ss_resid)
    return out


def omega_sq(aov, n):
    ms_resid = aov.loc["Residual", "sum_sq"] / aov.loc["Residual", "df"]
    ss_total = aov["sum_sq"].sum()
    out = {}
    for row in aov.index:
        if row == "Residual":
            continue
        ss = aov.loc[row, "sum_sq"]
        df = aov.loc[row, "df"]
        out[row] = max(0.0, (ss - df * ms_resid) / (ss_total + ms_resid))
    return out


def main():
    df = load_long(RESULTS_IN)
    print(f"Loaded {len(df)} runs: "
          f"{df['architecture'].nunique()} architectures x "
          f"{df['representation'].nunique()} representations x "
          f"{df['seed'].nunique()} seeds\n")

    model = smf.ols("rmse ~ C(architecture) + C(representation) + "
                    "C(architecture):C(representation)", data=df).fit()
    aov = anova_lm(model, typ=2)
    pes = partial_eta_sq(aov)
    oms = omega_sq(aov, len(df))

    print("=== TWO-WAY ANOVA (architecture x representation) ===")
    print(aov.round(4).to_string())
    print("\nEffect sizes (how much each factor matters):")
    label = {"C(architecture)": "architecture",
             "C(representation)": "representation",
             "C(architecture):C(representation)": "arch x rep interaction"}
    for k in aov.index:
        if k == "Residual":
            continue
        p = aov.loc[k, "PR(>F)"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {label.get(k, k):24s}  partial eta^2 = {pes[k]:.3f}  "
              f"omega^2 = {oms[k]:.3f}  p = {p:.2e} {sig}")

    print("\n=== MIXED-EFFECTS MODEL (seed = random effect) ===")
    mm = smf.mixedlm("rmse ~ C(architecture) + C(representation)",
                     data=df, groups=df["seed"]).fit(reml=True)
    print(mm.summary())

    eta_arch = pes.get("C(architecture)", 0)
    eta_rep = pes.get("C(representation)", 0)
    print("\n=== INTERPRETATION ===")
    print(f"Architecture partial eta^2 = {eta_arch:.3f}  "
          f"({'large' if eta_arch>0.14 else 'medium' if eta_arch>0.06 else 'small'} effect)")
    print(f"Representation partial eta^2 = {eta_rep:.3f}  "
          f"({'large' if eta_rep>0.14 else 'medium' if eta_rep>0.06 else 'small'} effect)")
    ratio = eta_arch / eta_rep if eta_rep > 0 else float("inf")
    print(f"Architecture accounts for ~{ratio:.1f}x as much variance as representation.")

    out = {"anova_partial_eta_sq": {label.get(k, k): float(v) for k, v in pes.items()},
           "anova_omega_sq": {label.get(k, k): float(v) for k, v in oms.items()},
           "anova_p": {label.get(k, k): float(aov.loc[k, "PR(>F)"])
                       for k in aov.index if k != "Residual"}}
    json.dump(out, open("results/factorial_stats.json", "w"), indent=2)
    print("\nSaved -> results/factorial_stats.json")


if __name__ == "__main__":
    main()