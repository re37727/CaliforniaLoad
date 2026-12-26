"""Noon Pacific forecast. Hour 18 represents 17:00 through 18:00 local time."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
HISTORY_INPUTS = [
    "previous_peak_mw",
    "same_weekday_peak_mw",
    "seven_day_peak_mean",
    "morning_demand",
    "morning_demand_change",
    "weekend",
    "season_sine",
    "season_cosine",
]
SOLAR_INPUTS = ["prior_midday_solar", "prior_solar_decline"]
ALL_INPUTS = HISTORY_INPUTS + SOLAR_INPUTS + ["published_peak_mw"]


def build_daily_data():
    hourly = pd.read_csv(ROOT / "hourly.csv", parse_dates=["date"])
    hourly = hourly.sort_values(["date", "end_hour"]).reset_index(drop=True)
    expected = pd.date_range("2019-01-01", "2025-12-31", name="date")
    if not pd.DatetimeIndex(hourly.date.unique()).equals(expected):
        raise ValueError("Check the date coverage of hourly.csv (2019–2025).")
    # EIA Hour is an ordinal on the 23/25-hour clock-change days.
    # All analysis hours are after the clock shift.
    assert not hourly.duplicated(["date", "end_hour"]).any()
    hours_in_day = hourly.groupby("date").end_hour.transform("size")
    assert hours_in_day.isin([23, 24, 25]).all()
    assert hourly.end_hour.eq(hourly.groupby("date").cumcount() + 1).all()
    hourly["clock"] = hourly.end_hour + 24 - hours_in_day
    hourly.loc[hourly.demand < 1000, "demand"] = np.nan
    hourly.loc[hourly.forecast <= 0, "forecast"] = np.nan
    days = expected

    def hourly_window(field, hours):
        part = hourly[hourly.clock.isin(hours)]
        return part.pivot(index="date", columns="clock", values=field).reindex(days)

    evening = range(18, 23)
    demand = hourly_window("demand", evening).max(axis=1, skipna=False)
    morning_demand = hourly_window("demand", [7, 8, 9, 10])
    noon_solar = hourly_window("solar", [12, 13, 14]).mean(axis=1, skipna=False)
    evening_solar = hourly_window("solar", [19, 20, 21]).mean(axis=1, skipna=False)
    year_angle = 2 * np.pi * (days.dayofyear - 1) / 365.25
    # Shift before dropping missing dates to preserve calendar lags (Week 7).
    daily = pd.DataFrame(
        {
            "peak": demand,
            "previous_peak_mw": demand.shift(1),
            "same_weekday_peak_mw": demand.shift(7),
            "seven_day_peak_mean": demand.shift(1).rolling(7).mean(),
            "morning_demand": morning_demand.mean(axis=1, skipna=False),
            "morning_demand_change": morning_demand[10] - morning_demand[7],
            "weekend": (days.dayofweek >= 5).astype(int),
            "season_sine": np.sin(year_angle),
            "season_cosine": np.cos(year_angle),
            "prior_midday_solar": noon_solar.shift(1),
            "prior_solar_decline": (noon_solar - evening_solar).shift(1),
            "published_peak_mw": hourly_window("forecast", evening).max(axis=1, skipna=False),
        },
        index=days,
    )
    print("Missing daily fields", daily.isna().sum().to_dict())
    daily = daily.dropna().copy()
    threshold = daily.loc[:"2020", "peak"].quantile(0.80)
    daily["high"] = (daily.peak >= threshold).astype(int)
    print("Peak threshold MW", threshold)
    print(daily.groupby(daily.index.year).high.agg(["size", "sum"]))
    daily.to_csv(RESULTS / "daily.csv")
    return daily, threshold, hourly
