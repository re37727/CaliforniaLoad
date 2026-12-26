"""Tests of a fixed alert rule. No setting is selected on the 2025 results."""

import numpy as np
import pandas as pd
from features import ALL_INPUTS, RESULTS
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score


def diagnose(forest, training, testing, cutoff):
    # Use the validation-selected cutoff, even when a feature is shuffled.
    def alert_f1(model, inputs, actual):
        alerts = model.predict_proba(inputs)[:, 1] >= cutoff
        return f1_score(actual, alerts, zero_division=0)

    importance = permutation_importance(
        forest,
        testing[ALL_INPUTS],
        testing.high,
        scoring=alert_f1,
        n_repeats=10,
        random_state=42,
        n_jobs=1,
    )
    ranking = pd.DataFrame(
        {
            "feature": ALL_INPUTS,
            "mean_f1_loss": importance.importances_mean,
            "shuffle_sd": importance.importances_std,
        }
    ).sort_values("mean_f1_loss", ascending=False)
    ranking.to_csv(RESULTS / "importance.csv", index=False)

    # Refit only the selected configuration. Never pick a seed by its test score.
    trials = []
    for seed in range(40, 50):
        replica = clone(forest).set_params(random_state=seed)
        replica.fit(training[ALL_INPUTS], training.high)
        flagged = replica.predict_proba(testing[ALL_INPUTS])[:, 1] >= cutoff
        trials.append(
            {
                "seed": seed,
                "hits": int(np.sum(flagged & testing.high.eq(1))),
                "false_alarms": int(np.sum(flagged & testing.high.eq(0))),
                "f1": f1_score(testing.high, flagged),
            }
        )
    stability = pd.DataFrame(trials)
    stability.to_csv(RESULTS / "stability.csv", index=False)
    print(ranking.head(4).round(4))
    print("F1 across ten seeds", stability.f1.agg(["min", "mean", "max"]))
    return ranking, stability
