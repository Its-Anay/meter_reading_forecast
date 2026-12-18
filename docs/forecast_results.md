# Day-ahead load forecast: results

**Setup.** One global XGBoost model over 300 households, predicting each half-hour of the
next day. Lags/rolling features are shifted >= 48 steps. Split: train < 2013-07-01, val
Jul-Sep 2013 (early stopping), test Oct 2013 - Feb 2014. All models scored on the same
1,983,494 test rows (target, lag_48 and lag_336 all present).

| model | MAE | RMSE | WAPE |
|---|---|---|---|
| naive_1d | 0.1338 | 0.2779 | 0.578 |
| naive_7d | 0.1350 | 0.2785 | 0.584 |
| xgboost | 0.1095 | 0.2107 | 0.474 |

XGBoost improves WAPE by 18.1% over the best baseline (naive_1d). Best iteration: 470.

**Observations**
- Errors peak around 18.5h (evening peak), where load is highest and noisiest.
- Night-time MAE is low for every model; the gap between models is mostly in the evening.
- Naive baselines copy one past day, so they inherit its noise (see the example plot);
  xgboost predictions are smoother, blending lags and rolling stats.
- Gain importance is led by: lag_48, lag_336, lag_96.
- Sharp individual-household spikes remain unpredictable; xgboost under-predicts them.

**Limitations**
- Actual temperature is used as a stand-in for a weather forecast (optimistic).
- `hh_mean_kwh` is computed on the train period, so it includes train rows' own targets
  (minor in-train target leakage); val/test are unaffected.
