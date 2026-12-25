# LakeCast scripts (added)

All run from the repo root (e.g. `python scripts/lakecast_validation.py`).
Requirements: `numpy pandas torch scikit-learn geopandas scipy requests`.

## Analysis (results from this work)

| Script | What it does | Inputs |
|---|---|---|
| `lakecast_hybrid.py` | Matched-row comparison; residual + blend hybrids | `tabular_features_clean.csv` |
| `lakecast_validation.py` | Random / temporal / spatial validation + risk-tier precision & recall | `tabular_features_clean.csv`, `site_coords.csv` |
| `lakecast_uncertainty.py` | Quantile GRU + 80% interval calibration | `tabular_features_clean.csv` |
| `lakecast_baseline_comparison.py` | Climatology + tuned gradient-boosted trees vs GRU | `tabular_features_clean.csv`, `site_coords.csv` |
| `lakecast_learning_curve.py` | Error vs training size (data-limited vs feature-limited) | `tabular_features_clean.csv` |
| `lakecast_error_diagnostic.py` | Error broken down by bloom size + figure | `tabular_features_clean.csv` |
| `lakecast_features.py` | Base vs engineered features (season, gap, lat/lon) | `tabular_features_clean.csv`, `site_coords.csv` |
| `lakecast_morphology.py` | HydroLAKES morphology join + test (result: no gain) | + `HydroLAKES_points_v10_shp.zip` |
| `lakecast_result_figures.py` | Redraws the two headline figures from result JSONs | `results/*.json` |

## Future (feature extension)

| Script | What it does | Notes |
|---|---|---|
| `lakecast_fetch_wqp_chem.py` | Pulls extra chemistry (nitrogen, Secchi, dissolved oxygen, pH) from the Water Quality Portal | **Run on your own machine (needs internet).** Resumable. Writes `data/chem_features.csv`. |
| `lakecast_features_extended.py` | Merges that chemistry and tests whether it improves the model | Run after the fetch finishes |

## Data to download (one time)

| File | Source | Where it goes |
|---|---|---|
| `HydroLAKES_points_v10_shp.zip` | hydrosheds.org, HydroLAKES, pour points, shapefile (79 MB) | `data/` |
| Extra chemistry | produced by `lakecast_fetch_wqp_chem.py` (WQP) | `data/chem_features.csv` |
| (optional, static) CyAN bloom frequency | EnviroAtlas CyanLakes, **geodatabase (FGDB)** version (has geometry, so it can be joined) | `data/` |
| (optional, big) NLCD land cover | mrlc.gov, Annual NLCD, Land Cover, CONUS | `data/` |

Note from the experiments so far: more rows, static lake attributes (morphology),
and fancier model architecture do **not** improve the forecast. The levers that
might are extra time-varying chemistry (above) and per-date satellite observation.
