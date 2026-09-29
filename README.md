# BloomCast National 

Forecasting harmful algal blooms (HABs) in lakes from routine water-quality
monitoring data, and testing a methodological question: **does the choice of
data representation matter more than the choice of model architecture for
next-observation chlorophyll-a forecasting?**

This repository holds the solo research track. The deployed web application is a
separate, collaboratively built demonstration artifact and is not part of the
graded research here.

---

## Research question

Harmful algal blooms are hard to forecast: chlorophyll-a is highly
autocorrelated, so a naive "next value equals last value" (persistence) baseline
is surprisingly strong. The question this project investigates is whether
forecasting gains come primarily from **model architecture** (Random Forest vs.
LSTM vs. GRU) or from **data representation** (raw values vs. log transform vs.
per-lake anomaly), and how much added environmental features contribute on top of
in-situ water chemistry.

The planned experiment is a full factorial:
**3 architectures x 3 representations x 2 feature sets = 18 cells**, evaluated
with lake-level cross-validation and analyzed with mixed-effects models and
effect-size attribution per factor.

---

## Data

**Source.** In-situ water quality observations from the U.S. Water Quality Portal
(WQP), pulled nationally, state by state and year by year, for lake / reservoir
site types, 2015–2025. Three characteristics: chlorophyll-a (the forecast
target), water temperature, and phosphorus (aggregated across Phosphorus, Total
Phosphorus mixed forms, Phosphate-phosphorus, and Orthophosphate reports).

**Scale.**
- Raw national pull: **507,826 site-date rows across 33,272 monitoring sites**
- Chlorophyll-a observations (the target): **90,939**
- After physical-bounds cleaning: **420,973 rows**
- After building lag features and dropping incomplete rows: **~30,000 rows across
  2,313 lakes**
- Matched held-out test set: **6,311 rows across 462 lakes**

**Cleaning.** National WQP data blends hundreds of agencies with inconsistent
units and entry errors. Values outside physically defensible bounds were removed
(not statistically trimmed, so the thresholds are justifiable): chlorophyll-a
0 < x <= 1500 ug/L; water temperature 0–40 C; phosphorus 0 < x <= 5 mg/L. This
removed ~42,700 impossible temperature values (including entries near 477,000)
and ~82,500 bad phosphorus values (including negatives). Target chlorophyll-a
was almost entirely clean (111 values removed).

Phosphorus is the weakest-cleaned feature: reliable unit conversion
(mg/L vs ug/L) requires the WQP unit column, which is not yet pulled, so
phosphorus is clipped to a plausible band rather than unit-corrected. This is a
known limitation.

---

## Method

**Task.** Predict the next chlorophyll-a observation for a lake from its recent
history. Features for the base model: chlorophyll-a lags (t-1, t-2), temperature
lags (t-1, t-2), and phosphorus.

**Evaluation split.** Random 80/20 split **at the lake level** (seed 42): test
lakes are entirely unseen during training. This measures generalization to new
lakes, which is a harder and more honest test than a within-lake or single-lake
holdout. (An earlier small-data version held out one designated control lake;
at national scale a random lake-level split is both feasible and more rigorous.)

**Leakage control.** The per-lake anomaly representation subtracts each lake's
baseline before modeling. That baseline is computed as an **expanding median**
using only each lake's prior observations (shifted to exclude the current row),
so no future information leaks into any prediction. An earlier version computed
the baseline over the full series (including future rows); this was corrected.

**Baselines.** Every model is compared, on the identical matched test rows,
against:
- **Persistence** — predict the last observed value (the strong baseline for
  autocorrelated series)
- **Per-lake median** — predict each lake's own historical median
- **Global median** — predict one value for all lakes

---

## Results so far

One factorial cell is complete: **Random Forest, raw representation, base
features.**

On the matched held-out test set (6,311 rows, 462 unseen lakes):

| Model                        | RMSE (ug/L) |
|------------------------------|-------------|
| Random Forest (this work)    | **30.4**    |
| Persistence (strongest naive)| 36.8        |
| Per-lake median              | 38.8        |

- **17% RMSE reduction over persistence**, 22% over per-lake median.
- R^2 = 0.34 on held-out lakes.

Honest note on comparison: an unmatched comparison (baselines scored on the full
national set, model scored on the denser lag-eligible subset) overstates the
improvement to roughly 64%. That is an artifact of scoring on different rows. The
**matched** figure above is the correct measure and the one reported.

Feature importance (Random Forest):

| Feature       | Importance |
|---------------|------------|
| chl_a lag t-1 | 0.42       |
| phosphorus    | 0.22       |
| chl_a lag t-2 | 0.20       |
| temp lag t-2  | 0.09       |
| temp lag t-1  | 0.06       |

The most recent chlorophyll lag leads but does not dominate (below the 0.6
threshold that would indicate the model is merely reproducing persistence).
Phosphorus is the second most important feature, evidence that water chemistry
carries signal independent of past chlorophyll — a result that motivates the
base-vs-enhanced feature axis of the factorial.

---

## Status and next steps

Working:
- National WQP data pipeline (pull, clean, build training set)
- Random Forest / raw / base cell
- Matched baseline comparison
- Leakage-safe expanding per-lake anomaly baseline

In progress / planned:
- Run remaining representations (log, per-lake anomaly) and architectures (LSTM,
  GRU) to complete the 18-cell factorial. The GRU model is not yet implemented.
- Enhanced feature set: NLDAS-2 atmospheric features and Sentinel-2 derived
  features, joined to observations by lake and date.
- Mixed-effects analysis across cells and effect-size attribution per factor
  (the test of "representation vs. architecture").
- Benchmark against published HAB models (Tick-Tick-Bloom, CyFi): pin the
  reference score, then run this method on the benchmark.
- Phosphorus unit harmonization (requires re-pulling the WQP unit column).

---

## Repository layout

- `scripts/fetch_wqp_national.py` — national WQP pull, state x year, checkpointed
- `scripts/clean_national_data.py` — physical-bounds cleaning
- `scripts/build_training_dataset.py` — lag features, target construction,
  optional weather/satellite joins
- `scripts/train_baseline.py` — Random Forest, raw representation
- `scripts/train_baseline_log.py` — Random Forest, log representation
- `scripts/train_lstm.py` — LSTM, raw/log representation
- `scripts/train_lstm_anomaly.py` — LSTM, per-lake anomaly (leakage-safe)
- `scripts/heldoutloop.py` — lake-level cross-validation loop
- `scripts/naivebaseline.py`, `scripts/persistence_benchmark.py`,
  `scripts/matched_baseline.py` — baselines
- `data/` — training data (not committed; regenerated by the pipeline)
- `results/` — metrics and run outputs

## Reproducing

```bash
python scripts/fetch_wqp_national.py        # pull national WQP data
python scripts/clean_national_data.py       # bounds cleaning
python scripts/train_baseline.py            # RF / raw / base cell
python scripts/matched_baseline.py          # matched persistence + median baselines
```

## Data provenance

In-situ water quality data: U.S. Water Quality Portal (waterqualitydata.us).
Atmospheric (NLDAS-2) and satellite (Sentinel-2) feature pipelines for the
enhanced feature set were developed collaboratively; this research consumes their
processed feature outputs as model inputs. All modeling, experimental design,
data cleaning, evaluation, and analysis in this repository are the author's own.
