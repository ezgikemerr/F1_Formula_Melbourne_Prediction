# F1 Melbourne (Albert Park) Finishing Position Prediction

Machine learning project that predicts the **finishing position** of each driver in the Melbourne Grand Prix **before the race**, using only pre-race information.

## Goal

For every driver in a race, predict the finishing position (1 = winner). Ranking the drivers inside a race by the predicted value gives the predicted order, winner and podium.

- **Target:** `position` (final classified finishing position), regression
- **Data:** Albert Park results from the [Jolpica F1 API](https://api.jolpi.ca/ergast/f1/) (Ergast successor), 1996–2026, 611 driver entries in 29 races
- **Model:** XGBoost regressor tuned with Optuna

## Features (pre-race only)

| Feature | Description |
|---|---|
| `grid` | Starting grid position (pit lane starts placed behind the last grid slot) |
| `driver_prev_races` | Number of earlier Melbourne races of the driver |
| `driver_prev_avg_finish` | Driver's average finishing position in earlier Melbourne races |
| `team_prev_avg_finish` | Team's average finishing position in earlier Melbourne races (renamed teams share one history) |
| `driver_age` | Driver age on race day |
| `n_drivers` | Number of drivers in the race |

History features only use earlier races. The race `status` (finished, retired, ...) is known only after the race and is **not** used (data leakage). Missing history values (a first Melbourne race) are kept as missing, XGBoost handles them natively.

## Method

1. Data loading and exploration
2. Feature selection (correlation, eta squared, Cramér's V)
3. Data cleaning (dates, `grid == 0`, renamed teams)
4. Feature engineering (history features, age, field size)
5. Time-based split by whole races: 21 train / 4 validation / 4 test races
6. Models: dummy baseline → default XGBoost → XGBoost tuned with Optuna (validation MAE)
7. Final evaluation on the test set (used once)

## Results

| Model | MAE validation | Spearman validation | MAE test | Spearman test |
|---|---|---|---|---|
| Dummy (median position) | 5.000 | – | – | – |
| XGBoost default | 4.450 | 0.374 | 4.851 | 0.254 |
| **XGBoost tuned (Optuna)** | **3.488** | **0.644** | **4.319** | **0.426** |

MAE = average number of positions the prediction is away from the real position. Spearman = rank correlation of the predicted and real order, calculated per race and averaged.

On the 4 test races (2023–2026) the model predicted the winner in 2 of 4 races and the podium overlap was 1, 1, 2 and 3 drivers out of 3.

## Predictions on the test races

The model only sees pre-race information (grid position and Melbourne history). Predicted order = drivers sorted by predicted position inside each race.

| Race | Predicted winner | Actual winner | Correct | Podium overlap | Race MAE | Race Spearman |
|---|---|---|---|---|---|---|
| 2023 | Verstappen | Verstappen | Yes | 1 / 3 | 5.089 | 0.189 |
| 2024 | Piastri | Sainz | No | 1 / 3 | 4.237 | 0.379 |
| 2025 | Norris | Norris | Yes | 2 / 3 | 3.822 | 0.597 |
| 2026 | Antonelli | Russell | No | 3 / 3 | 4.143 | 0.537 |

Full per-driver predictions (predicted vs actual position) are saved in `data/processed/test_predictions.csv`, and the chart is in `reports/test_predictions.png`.

Once the grid of the next Melbourne race is known, the saved model can predict that race in the same way.

## Limitations

- Validation and test sets contain only 4 races each, so the metrics are noisy.
- The test races belong to a newer era of car regulations than most training data.
- Retirements and race incidents cannot be predicted from pre-race information.
- The model is trained on Melbourne only (history features are circuit specific), so it cannot be used for other circuits.

## Project structure

```
data/raw/          raw Albert Park results (Jolpica API)
data/processed/    train / validation / test splits
models/            saved model (joblib)
notebook/          experiment notebook
requirements.txt   Python dependencies
```

## Setup

```
uv venv --python 3.12.13 .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
```

Then open the notebook in `notebook/` with the `.venv` kernel and run it from top to bottom.

# Details

All report's information in the reports section. 

