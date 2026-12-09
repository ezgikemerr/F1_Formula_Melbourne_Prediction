# Project Report: F1 Melbourne Finishing Position Prediction

Short report with the key findings of the data analysis, the modelling and the results. The code is in the notebook (`notebook/`), the summary is in the main `README.md`.

## 1. Problem and data

- **Goal:** predict the finishing position of every driver at the Melbourne (Albert Park) Grand Prix **before the race**, using only pre-race information.
- **Target:** `position` (final classified position, 1 = winner), regression. Ranking the predictions inside a race gives the predicted order, winner and podium.
- **Data:** Jolpica F1 API (Ergast successor), 611 driver entries in 29 races (1996–2026). 2020 and 2021 are missing because no race was held in Melbourne.
- **Quality:** no missing values, no duplicates, finishing positions are unique in every race and the maximum position equals the field size in all 29 races.
- **Field size** changes between 18 (2015) and 24 (2010) drivers, so the same position number means different things in different years.

## 2. Key findings from the data analysis

### 2.1 Target

Positions 1 to 18 occur exactly once per race (29 times), higher positions are rarer because the field size changes. There is no skew or outlier problem, but every position is used exactly once per race, so predictions are ranked inside each race.

![Target distribution](figures/01_target_distribution.png)

### 2.2 Starting grid is the strongest single signal

`grid` has a moderate positive relationship with `position` (Pearson 0.430, Spearman 0.434, about 18.5% of the variance). The average finishing position rises from about 6 (pole) to about 15–16 (back of the grid), but the line is flatter than `position = grid`: front-runners can only lose places, back-markers can only gain places. Even from pole, drivers finished between 1st and 19th.

![Grid vs finishing position](figures/02_grid_vs_position.png)

### 2.3 The grid explains recent seasons better

The mean absolute difference between grid and finishing position is about 5.0 positions over all 29 races, but it varies from about 2.3 (2017) to about 8.2 (2002). The seasons 2015–2019 are the most predictable from the grid. This is one reason the time period matters (hypothesis: better reliability, not tested).

![Grid error by season](figures/03_grid_error_by_season.png)

### 2.4 Teams carry signal, but it depends on the era

The median finishing position differs clearly between teams (Mercedes about 3.5, Ferrari about 4, McLaren about 6), but the boxes are very wide because a team's strength changes over 30 years. Teams were also renamed, so renamed teams were merged into one lineage (toro_rosso / alphatauri → rb, racing_point → aston_martin, renault → alpine, alfa → sauber).

![Finishing position by team](figures/04_position_by_team.png)

### 2.5 Drivers: sparse history

129 different drivers, 34 of them appear only once. About 21% of the rows are a driver's first Melbourne race, so they have no history. Raw `driverId` was not used as a feature (too many rare categories, risk of memorising drivers).

### 2.6 Retirements limit the achievable accuracy

Only 39.9% of the entries finished on the lead lap, about 38% did not finish. The race status almost determines the finishing position (eta squared 0.74), but it is only known **after** the race, so it is **data leakage** and was never used as a feature. Who retires cannot be predicted from pre-race data, which sets a ceiling on the model accuracy.

![Finishing position by status group](figures/05_position_by_status.png)

### 2.7 Feature selection

For categorical columns the adjusted eta squared was used, because the raw value grows with the number of categories: `constructorId` 0.120, `driverId` only 0.039, `status` 0.718 (leakage).

![Eta squared of categorical features](figures/06_eta_squared_categorical.png)

Created features (built only from earlier races) and their relationship with the target:

| Feature | Relationship with `position` |
|---|---|
| `grid` | Pearson 0.43 (strongest) |
| `team_prev_avg_finish` | Pearson 0.20, 14.1% structural missing |
| `driver_prev_races` | Pearson −0.20 (more experience at Melbourne, better finish) |
| `driver_prev_avg_finish` | Pearson 0.11, 21.1% structural missing |
| `driver_age` | Pearson −0.08, weak |
| `n_drivers` | Pearson 0.10, partly mechanical |

Not used: `season`, `round`, `race_date`, `dob`, `driverId`, `constructorId` as direct inputs, and `status` (leakage). The history features are weaker than `grid` because they come only from earlier Melbourne races. Missing history is kept as missing, XGBoost handles it natively.

![Feature correlations](figures/07_feature_correlations.png)

## 3. Method

- **Split:** by whole races in time order, no random split. 21 training races (450 rows, 1996–2016), 4 validation races (2017–2022) and 4 test races (2023–2026).
- **Models:** Dummy (median position) → XGBoost with default parameters → XGBoost tuned with Optuna (50 trials, validation MAE). The test set was used once at the end.
- **Metrics:** MAE (average number of positions the prediction is away from the real position) and the mean per-race Spearman correlation (quality of the predicted order).

## 4. Results

| Model | MAE validation | Spearman validation | MAE test | Spearman test |
|---|---|---|---|---|
| Dummy (median position) | 5.000 | – | – | – |
| XGBoost default | 4.450 | 0.374 | 4.851 | 0.254 |
| **XGBoost tuned (Optuna)** | **3.488** | **0.644** | **4.319** | **0.426** |

The default model overfits (training MAE 0.127). Tuning reduced this (training MAE 3.089). The tuned model is on average about 4.3 positions away from the real finishing position on the test races.

![MAE by dataset](figures/09_mae_by_dataset.png)

`grid` is also the most important feature of the tuned model.

![Feature importance](figures/08_feature_importance.png)

### Test races

| Race | Predicted winner | Actual winner | Podium overlap | MAE | Spearman |
|---|---|---|---|---|---|
| 2023 | Verstappen | Verstappen | 1 / 3 | 5.089 | 0.189 |
| 2024 | Piastri | Sainz | 1 / 3 | 4.237 | 0.379 |
| 2025 | Norris | Norris | 2 / 3 | 3.822 | 0.597 |
| 2026 | Antonelli | Russell | 3 / 3 | 4.143 | 0.537 |

The winner was predicted correctly in 2 of 4 races. The predictions are compressed towards the middle of the field (about 3.5 to 18 for real positions from 1 to 22), which is typical for a regression model that minimises the average error.

![Predicted vs actual in the test races](figures/10_test_predicted_vs_actual.png)

### Where the error comes from

| Group | Drivers | MAE | Share of total error |
|---|---|---|---|
| Did not finish | 40 | 4.59 | 52.5% |
| Finished (classified) | 41 | 4.05 | 47.5% |

Retirements are somewhat harder to predict, but the error is spread almost proportionally. Even the drivers who finished are about 4 positions away on average.

## 5. Limitations

- Validation and test sets contain only 4 races each, so the metrics are noisy.
- The test races belong to a newer era of car regulations than most training data.
- Retirements and race incidents cannot be predicted from pre-race information.
- The model is trained on Melbourne only (history features are circuit specific), it cannot be used for other circuits.
- The feature selection analysis used all 611 rows, including the test period. The selection was made on simple relationships, but it should be repeated on the training data only for a strict evaluation.
- The simple rule `position = grid` was not evaluated on the test races. The grid error of about 5.0 positions mentioned above is the average over all 29 races, so the comparison with the model is not like for like.

## 6. Next steps

- Add qualifying lap time gaps (more informative than the grid position).
- Extend to all circuits with circuit-independent features (FastF1 / Jolpica) and validate walk-forward over the races.
- Serve the model with FastAPI and a Streamlit app.
