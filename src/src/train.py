"""Time-based validation, then final fit and predictions.

Usage: python src/train.py
Writes validation_predictions.csv, data/december_chart_inputs_filled.csv, outputs/metrics.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge

from features import make_features, clean

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
PARAMS = dict(objective="l1", learning_rate=0.04, n_estimators=900, num_leaves=63,
              min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=1.0, random_state=SEED, verbose=-1)


def target(df):  # model rate per mile in log space, so error scales with trip length
    return np.log(df["posted_rate"] / df["distance"])


def to_rate(pred_log, df):
    return np.exp(pred_log) * df["distance"].values


def metrics(y, p):
    err = p - y
    return dict(MAE=float(np.mean(np.abs(err))), RMSE=float(np.sqrt(np.mean(err ** 2))),
                MAPE=float(np.mean(np.abs(err) / y) * 100),
                R2=float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)))


def fit_lgb(X, y):
    return lgb.LGBMRegressor(**PARAMS).fit(X, y)


def main():
    train = clean(pd.read_csv(ROOT / "data/train_test.csv"))
    val = pd.read_csv(ROOT / "data/validation.csv")
    out = {}

    # ---- Validation: chronological split. Final predictions are for Nov-Dec, i.e. the future. ----
    cut = pd.Timestamp("2025-09-01")
    tr, te = train[train.date < cut], train[train.date >= cut]
    Xtr, Xte = make_features(tr), make_features(te)
    y = te["posted_rate"].values
    base = tr.assign(rpm=tr.posted_rate / tr.distance).groupby(
        ["equipment", pd.cut(tr.distance, [0, 150, 300, 600, 1000, 2000, 4000])], observed=False).rpm.median()
    key = list(zip(te.equipment, pd.cut(te.distance, [0, 150, 300, 600, 1000, 2000, 4000])))
    p_base = np.array([base[k] for k in key]) * te.distance.values
    out["baseline_median_rate_per_mile"] = metrics(y, p_base)
    m_lin = Ridge(alpha=1.0).fit(Xtr.fillna(Xtr.median()), target(tr))
    out["ridge_log_rpm"] = metrics(y, to_rate(m_lin.predict(Xte.fillna(Xtr.median())), te))
    m = fit_lgb(Xtr, target(tr))
    out["lightgbm_holdout_Sep_Oct"] = metrics(y, to_rate(m.predict(Xte), te))
    # Also a random 80/20 split, to show how much a random split would flatter the model.
    rs = np.random.RandomState(SEED).rand(len(train)) < 0.8
    mr = fit_lgb(make_features(train[rs]), target(train[rs]))
    r_te = train[~rs]
    out["lightgbm_random_split_(optimistic)"] = metrics(r_te.posted_rate.values,
                                                       to_rate(mr.predict(make_features(r_te)), r_te))
    imp = dict(zip(Xtr.columns, m.feature_importances_.tolist()))
    out["feature_importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))

    # ---- Final: refit on all labeled data, predict the 12,000 validation loads. ----
    Xall = make_features(train)
    final = fit_lgb(Xall, target(train))
    pred = to_rate(final.predict(make_features(val)), val)
    sub = pd.DataFrame({"load_id": val.load_id, "predicted_rate": np.round(pred, 2)})
    sub.to_csv(ROOT / "validation_predictions.csv", index=False)

    # ---- December chart: only date varies. The file has no market_index / quote_signal, so we use
    # the December average of each by date from validation.csv (inputs are known, not labels). ----
    dec = pd.read_csv(ROOT / "data/december_chart_inputs.csv")
    d = dec.copy()
    d["date"] = pd.to_datetime(d["date"])
    v2 = clean(val)
    daily = v2.groupby("date")[["market_index", "quote_signal"]].mean()
    lane = train[(train.pickup == "Lexington") & (train.delivery == "Fort Wayne")]
    coords = lane.iloc[0]
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        d[c] = coords[c]
    d["market_index"] = d["date"].map(daily["market_index"]).fillna(daily["market_index"].mean())
    d["quote_signal"] = d["date"].map(daily["quote_signal"]).fillna(daily["quote_signal"].mean())
    # the chart inputs are for 2025 days; model uses only day-of-week from the date
    dec["predicted_rate"] = np.round(to_rate(final.predict(make_features(d)), d), 2)
    dec.to_csv(ROOT / "data/december_chart_inputs_filled.csv", index=False)

    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
