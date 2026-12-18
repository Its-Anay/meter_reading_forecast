# Anomaly detection results

**Setup.** Unit = household-day with all 48 readings (114,195 train / 26,349 val /
41,160 test days, split by date). Eight household-relative features (day vs the household's
own train-period median/mean profile) feed an Isolation Forest (300 trees,
max_samples 2048) fit on unmodified train days. No labels exist, so synthetic faults
(2% of days per kind, 8% total) are injected into val (threshold maximizing F1: 0.5018) and
test (different seed).
Test: precision 0.547, recall 0.539, F1 0.543,
ROC-AUC 0.897, PR-AUC 0.457, FPR on normal days 0.039.

| Kind | spike | theft_drop | flatline | zero_gap |
|---|---|---|---|---|
| Recall | 0.260 | 0.022 | 0.899 | 0.977 |

**Observations.**
1. `zero_gap` and `flatline` are easy: long zero runs / identical-value runs are extreme on
   `zero_frac` / `max_flat_run`, which almost never occur in normal days.
2. `theft_drop` is nearly undetectable: a day scaled to 15-40% looks like an ordinary
   low-usage day (household away, holiday) because the shape (profile_corr, cv) is unchanged.
   It needs multi-day context (sustained drop vs recent level), not one day in isolation.
3. `spike` is hard: 1-3 slots at 5-10x often stay within the household's natural peak variability
   (`peak_ratio`, `max_jump_ratio` have heavy tails), especially for households with spiky loads.

**Limitations.** "Normal" days may contain real, unlabelled anomalies (label noise), so precision
is pessimistic. Injected faults are idealised; real faults are subtler.

**Utility.** `theft_drop` = revenue protection (under-reporting / meter bypass); `flatline` and
`zero_gap` = meter-fault and comms-failure detection; `spike` = metering errors or unusual load.
