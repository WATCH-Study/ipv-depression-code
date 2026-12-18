# WATCH cohort: intimate partner violence and subsequent depression

Analysis code for the manuscript *Intimate partner violence and subsequent depression among Tamil-speaking, refugee/conflict-affected and Australian-born women: a six-wave Australian cohort study of women recruited in pregnancy* (WATCH cohort, New South Wales sites).

This repository contains code only. It contains no participant data.

## Requirements

Python 3.12 with the packages in `requirements.txt` (the analysis used statsmodels 0.15.0):

```
pip install -r requirements.txt
```

## Data

The WATCH data contain sensitive information on violence and mental health and are not publicly available. De-identified data are available on reasonable request to the corresponding author, subject to approval by the South Western Sydney Local Health District Human Research Ethics Committee and a data access agreement. Requests may also be made through the [Australian Data Archive](https://ada.edu.au/).

Approved users should place these files in a folder named `data`, or set the `WATCH_DATA_DIR` environment variable to the folder that holds them:

`T1_Sydney.xlsx`, `T2_Sydney.xlsx`, `T3_Sydney.xlsx`, `T4_Sydney.xlsx`, `T5_Database_Sydney.xlsx`, `T6_Database_Sydney.xlsx`, `T6_Database_Sydney_Tamil.xlsx`

## Running the analysis

Run the scripts from the repository folder, in this order. Later scripts read files written by earlier ones.

| Step | Script | Purpose |
|---|---|---|
| 1 | `load.py` | Reads the six wave files (T1 to T6), harmonises column names, writes `fr.pkl` |
| 2 | `derive.py` | Builds the person-wave dataset `long.pkl`: baseline group membership, IPV (15-item WATCH construct, DV7 to DV21), current major depressive episode and PTSD (MINI algorithms), baseline trauma (19-item inventory), covariates, time since baseline and lags |
| 3 | `models.py` | Primary lagged models, adjusted models, trauma adjustment, stratified models, trajectories, sensitivity analyses, attrition, inverse-probability weighting and within-person change; writes `results.json` |
| 4 | `adj_fix.py` | Refits the adjusted lagged models with wave coded T2 to T6 (reference T2); updates `results.json` |
| 5 | `extra.py` | Participant flow and dates, per-wave prevalence with Wilson intervals and tests, IPV-component models, Sri Lanka and India comparison, baseline trauma items; updates `results.json` |
| 6 | `desc.py` | Prints wave-by-group prevalence tables |
| 7 | `figs.py` | Figures 1 and 2, written to `fig/` |
| 8 | `supp_tables.py` | Supplementary Tables S1 to S10, written to `tables.json` |

## Statistical methods

Models are generalised estimating equations (statsmodels `GEE`) with a logit link, an exchangeable working correlation and the Mancl-DeRouen bias-reduced covariance (`cov_type="bias_reduced"`). Weighted models use an independence working correlation and robust standard errors.
