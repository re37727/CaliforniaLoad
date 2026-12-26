"""Noon forecasts for California ISO. Run this file in PyCharm."""

import os
import sys
from pathlib import Path
from time import perf_counter

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".mpl")
for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import sklearn
from features import ALL_INPUTS, HISTORY_INPUTS, RESULTS, SOLAR_INPUTS, build_daily_data
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def alert_metrics(actual, decision):
    tn, fp, fn, tp = confusion_matrix(actual, decision, labels=[0, 1]).ravel()
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / len(actual),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "cost": fp + 3 * fn,
    }


def demand_metrics(observed_mw, prediction):
    error = observed_mw - prediction
    return {
        "mae": mean_absolute_error(observed_mw, prediction),
        "rmse": np.sqrt((error**2).mean()),
        "mape": 100 * (abs(error) / observed_mw).mean(),
        "r2": r2_score(observed_mw, prediction),
    }


def predict_peak_mw(training, testing, forecasts):
    predictions = {
        "Yesterday": testing.previous_peak_mw,
        "Last week": testing.same_weekday_peak_mw,
        "Published": testing.published_peak_mw,
    }
    for name, columns, model in [
        (
            "History RF",
            HISTORY_INPUTS,
            RandomForestRegressor(n_estimators=160, min_samples_leaf=3, random_state=SEED),
        ),
        (
            "History solar RF",
            HISTORY_INPUTS + SOLAR_INPUTS,
            RandomForestRegressor(n_estimators=160, min_samples_leaf=3, random_state=SEED),
        ),
        ("Ridge correction", ALL_INPUTS, make_pipeline(StandardScaler(), Ridge(alpha=10))),
        (
            "RF correction",
            ALL_INPUTS,
            RandomForestRegressor(n_estimators=160, min_samples_leaf=8, random_state=SEED),
        ),
    ]:
        correction = name.endswith("correction")
        target = training.peak - training.published_peak_mw if correction else training.peak
        model.fit(training[columns], target)
        values = model.predict(testing[columns])
        predictions[name] = values + testing.published_peak_mw if correction else values
    scores = {}
    for name, values in predictions.items():
        forecasts[name + " MW"] = values
        scores[name] = demand_metrics(testing.peak, values)
    table = pd.DataFrame(scores).T
    table.to_csv(RESULTS / "regression.csv")
    print(table.round(4))


def tune_forest(training, validation):
    # Only past years can predict a validation year (Week 6, bagging).
    years = training.index.year
    time_folds = [
        (np.where(years < validation_year)[0], np.where(years == validation_year)[0])
        for validation_year in (2021, 2022, 2023)
    ]
    grid = {"n_estimators": [80, 160], "max_depth": [5, None], "min_samples_leaf": [2, 8]}
    forest_search = GridSearchCV(
        RandomForestClassifier(bootstrap=True, max_features="sqrt", random_state=SEED),
        grid,
        cv=time_folds,
        scoring="f1",
        error_score="raise",
        refit=True,
        n_jobs=1,
    )
    start = perf_counter()
    forest_search.fit(training[ALL_INPUTS], training.high)
    print("Grid seconds including refit", perf_counter() - start, forest_search.best_params_)
    pd.DataFrame(forest_search.cv_results_).to_csv(RESULTS / "grid.csv", index=False)
    scores = forest_search.predict_proba(validation[ALL_INPUTS])[:, 1]
    cutoff_scores = pd.DataFrame(
        [
            dict(cutoff=candidate, **alert_metrics(validation.high, scores >= candidate))
            for candidate in candidate_cutoffs()
        ]
    )
    cutoff_scores.to_csv(RESULTS / "validation.csv", index=False)
    cutoff = cutoff_scores.sort_values(["f1", "recall"], ascending=False).iloc[0].cutoff
    print("Frozen threshold", cutoff)
    return forest_search.best_estimator_, forest_search.refit_time_, cutoff


def candidate_cutoffs():
    return np.arange(1, 20) / 20


def compare_alerts(training, validation, testing, high_peak_mw, forecasts):
    forest, seconds, cutoff = tune_forest(training, validation)
    # Weeks 8 and 9: linear log odds versus an MLP with ReLU and Adam.
    baselines = {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=15, random_state=SEED),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(12,),
                learning_rate_init=0.003,
                batch_size=32,
                activation="relu",
                solver="adam",
                max_iter=500,
                random_state=SEED,
            ),
        ),
        "Default RF": RandomForestClassifier(random_state=SEED),
    }
    scores = {
        "Published": dict(
            **alert_metrics(testing.high, testing.published_peak_mw >= high_peak_mw),
            seconds=np.nan,
        )
    }
    forecasts["Published"] = (testing.published_peak_mw >= high_peak_mw).astype(int)
    for name, model in baselines.items():
        start = perf_counter()
        model.fit(training[ALL_INPUTS], training.high)
        elapsed = perf_counter() - start
        forecasts[name] = model.predict(testing[ALL_INPUTS])
        scores[name] = dict(**alert_metrics(testing.high, forecasts[name]), seconds=elapsed)
    print("MLP epochs", baselines["MLP"][-1].n_iter_)
    for name, feature_names in [
        ("Independent", HISTORY_INPUTS),
        ("Independent solar", HISTORY_INPUTS + SOLAR_INPUTS),
    ]:
        model = RandomForestClassifier(random_state=SEED)
        start = perf_counter()
        model.fit(training[feature_names], training.high)
        elapsed = perf_counter() - start
        forecasts[name] = model.predict(testing[feature_names])
        scores[name] = dict(**alert_metrics(testing.high, forecasts[name]), seconds=elapsed)
    # Week 6 hard voting: two of three individual classifiers must agree.
    voters = ["Logistic", "Tree", "MLP"]
    forecasts["Vote"] = (forecasts[voters].sum(axis=1) >= 2).astype(int)
    scores["Vote"] = dict(
        **alert_metrics(testing.high, forecasts.Vote),
        seconds=sum(scores[k]["seconds"] for k in voters),
    )
    forecasts["probability"] = forest.predict_proba(testing[ALL_INPUTS])[:, 1]
    for name, decision_cutoff in [("RF 0.50", 0.50), ("Selected RF", cutoff)]:
        forecasts[name] = (forecasts.probability >= decision_cutoff).astype(int)
        scores[name] = dict(**alert_metrics(testing.high, forecasts[name]), seconds=seconds)
    metrics = pd.DataFrame(scores).T
    metrics.to_csv(RESULTS / "metrics.csv")
    print(metrics.round(4).to_string())
    # Sensitivity only. The testing year must not set the operating cutoff.
    policies = pd.DataFrame(
        [
            dict(
                cutoff=candidate,
                **alert_metrics(testing.high, forecasts.probability >= candidate),
            )
            for candidate in candidate_cutoffs()
        ]
    )
    policies.to_csv(RESULTS / "thresholds.csv", index=False)
    return metrics, cutoff, forest


def analyse_sunset_ramps(hourly, forecasts, high_peak_mw):
    # Realised weather-dependent generation enters only this retrospective analysis.
    part = hourly[hourly.date.isin(forecasts.index) & hourly.clock.between(6, 23)].copy()
    part["net"] = part.demand - part.solar - part.wind
    wide = part.pivot(
        index="date", columns="clock", values=["demand", "solar", "wind", "net"]
    )
    aligned = wide.reindex(forecasts.index).dropna()
    ramps = pd.DataFrame(index=aligned.index)
    for series in ["demand", "solar", "wind", "net"]:
        ramps[series] = aligned[series][20] - aligned[series][13]
    ramps["high"] = forecasts.loc[ramps.index, "peak"] >= high_peak_mw
    ramps["steep"] = ramps.net >= ramps.net.quantile(0.9)
    assert np.allclose(ramps.net, ramps.demand - ramps.solar - ramps.wind)
    ramps.to_csv(RESULTS / "ramps.csv")
    profile = (
        part[part.date.isin(ramps.index)]
        .groupby("clock")[["demand", "solar", "wind", "net"]]
        .mean()
    )
    profile.to_csv(RESULTS / "profile.csv")
    print("Matched days", len(ramps), ramps.mean(), pd.crosstab(ramps.steep, ramps.high))
    return profile, ramps


def main():
    print("Python", sys.version.split()[0], "sklearn", sklearn.__version__)
    daily, high_peak_mw, hourly = build_daily_data()
    training, validation, testing = daily.loc[:"2023"], daily.loc["2024"], daily.loc["2025"]
    assert (
        training.index.max() < validation.index.min()
        and validation.index.max() < testing.index.min()
    )
    assert "peak" not in ALL_INPUTS and "high" not in ALL_INPUTS
    forecasts = testing[["peak", "high", "published_peak_mw"]].copy()
    metrics, cutoff, forest = compare_alerts(
        training, validation, testing, high_peak_mw, forecasts
    )
    predict_peak_mw(training, testing, forecasts)
    forecasts.to_csv(RESULTS / "predictions.csv")
    profile, ramps = analyse_sunset_ramps(hourly, forecasts, high_peak_mw)
    from diagnostics import diagnose

    ranking, stability = diagnose(forest, training, testing, cutoff)
    from charts import draw

    draw(forecasts, metrics, profile, ramps, cutoff, high_peak_mw, ranking, stability)
    print("Finished", RESULTS)
    if sys.platform == "win32" and "--no-open" not in sys.argv:
        try:
            os.startfile(str(RESULTS / "dashboard.png"))
        except OSError:
            print("Open results/dashboard.png manually.")


if __name__ == "__main__":
    main()
