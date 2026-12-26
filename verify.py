"""Check one run against frozen outputs and independently re-count decisions."""

from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
for file in (root / "reference").glob("*.csv"):
    reference = pd.read_csv(file)
    current = pd.read_csv(root / "results" / file.name)
    columns = [s for s in reference if "time" not in s and s != "seconds"]
    pd.testing.assert_frame_equal(reference[columns], current[columns], rtol=1e-7, atol=1e-8)
daily = pd.read_csv(root / "results/daily.csv", index_col=0, parse_dates=True)
predictions = pd.read_csv(root / "results/predictions.csv", index_col=0, parse_dates=True)
assert daily.index.is_unique and len(daily) == 2483
assert len(predictions) == 349 and predictions.high.sum() == 47
assert predictions.index.equals(daily.loc["2025"].index)
assert (predictions.high == (predictions.peak >= daily.loc[:"2020"].peak.quantile(0.8))).all()
assert (predictions.Vote == (predictions[["Logistic", "Tree", "MLP"]].sum(axis=1) >= 2)).all()
assert (predictions["Selected RF"] == (predictions.probability >= 0.55)).all()
assert (predictions.high == predictions["Selected RF"]).sum() == 341
ramps = pd.read_csv(root / "results/ramps.csv")
assert np.allclose(ramps.net, ramps.demand - ramps.solar - ramps.wind)
assert (ramps.steep & ~ramps.high).sum() == 23
print("Passed: reference results, dates, labels, majority vote, thresholds and ramps.")


trials = pd.read_csv(root / "results/stability.csv")
assert trials.seed.tolist() == list(range(40, 50))
assert np.isclose(trials.loc[trials.seed == 42, "f1"].item(), 80 / 88)
assert set(pd.read_csv(root / "results/importance.csv").feature) == set(daily.columns) - {
    "peak",
    "high",
}
print("Passed fixed-cutoff stability and feature coverage.")

# Recalculate the operating point on validation days only.
validation = pd.read_csv(root / "results/validation.csv")
chosen = validation.sort_values(["f1", "recall"], ascending=False).iloc[0]
assert np.isclose(chosen.cutoff, 0.55)
regression = pd.read_csv(root / "results/regression.csv", index_col=0)
for method, row in regression.iterrows():
    errors = predictions[method + " MW"] - predictions.peak
    assert np.isclose(errors.abs().mean(), row.mae)
    assert np.isclose(np.sqrt((errors ** 2).mean()), row.rmse)
print("Verified validation cutoff and every demand model's MAE and RMSE.")
