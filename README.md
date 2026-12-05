# Freight Rate Prediction

Predicts the rate (`posted_rate`) of a freight load from lane, distance, equipment, weight, market index and quote signal.

## Data

The assessment files are not committed (they belong to Spotter). Put `train_test.csv`, `validation.csv` and `december_chart_inputs.csv` from the assessment package in `data/` (the last one is included here). `validation_predictions_template.csv` is not needed: the ids come from `validation.csv`.

## Run

```bash
python -m pip install -r requirements.txt
python src/train.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs_filled.csv
```

Outputs:
- `validation_predictions.csv`: exactly `load_id,predicted_rate`, 12,000 rows.
- `data/december_chart_inputs_filled.csv`: the 31 December rows with `predicted_rate` filled.
- `scorer_results/candidate_december.png`: chart from the provided `score.py`.
- `outputs/metrics.json`: validation metrics.

## Approach

- **Split:** chronological. Train on Jan-Aug 2025, test on Sep-Oct 2025, because the final loads are Nov-Dec. A random split is also reported, and it is too optimistic.
- **Target:** log of rate per mile, multiplied back by distance.
- **Model:** LightGBM with an L1 loss, which is not thrown off by rate spikes. Final model is refit on all labeled data.
- **Cleaning:** negative weights made positive (292 rows); missing weight and market_index kept as NaN with flags; coordinates used instead of city names because 8 validation cities are not in training; no month feature because Nov-Dec is not in training.
- **December chart:** the input file has no market_index or quote_signal, so the December daily averages from `validation.csv` (inputs only, no labels) are used, with Lexington and Fort Wayne coordinates taken from training.

## Results (Sep-Oct holdout)

| Model | MAE ($) | MAPE | R2 |
|---|---|---|---|
| Median rate-per-mile table | 140.0 | 6.4% | 0.825 |
| Ridge on log rate-per-mile | 167.9 | 7.1% | 0.815 |
| LightGBM (final) | 133.5 | 5.6% | 0.824 |
| LightGBM, random split (optimistic) | 94.6 | 4.2% | 0.819 |

LightGBM beats the simple table only slightly. Most of the signal is distance and equipment. R2 is held down by a small number of extreme rate outliers.
