"""Figures are rebuilt from the current run, including the two solar diagnostics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from features import RESULTS
from matplotlib import dates

BLUE, NAVY, GOLD, TEAL = "#2379AD", "#202C34", "#D46518", "#078262"
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.edgecolor": "#CAD2D7",
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": "#E4E8EB",
        "grid.linewidth": 0.6,
        "ytick.major.size": 0,
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
    }
)


def finish(fig, name):
    fig.savefig(RESULTS / (name + ".png"), dpi=260, facecolor="white")
    from PIL import Image

    with Image.open(RESULTS / (name + ".png")) as image:
        image.convert("L").save(RESULTS / (name + "_print.png"))
    plt.close(fig)


def curves(ax, profile):
    for label, color in [("demand", BLUE), ("solar", GOLD), ("net", TEAL)]:
        ax.plot(
            profile.index,
            profile[label] / 1000,
            color=color,
            label=label.title(),
            lw=2.4,
            ls={"demand": "-", "solar": "--", "net": "-."}[label],
        )
    ax.set(xticks=[6, 9, 12, 15, 18, 21, 23], xlabel="Hour ending, Pacific time", ylabel="GW")
    ax.axvspan(17, 22, color="#E4F4FE", zorder=-1)
    ax.legend(ncol=3, frameon=False, fontsize=9, loc="upper left")
    ax.set_ylim(-1, profile.demand.max() / 1000 + 8)
    ax.set_xlim(6, 23)
    ax.set_title("Mean hourly power, 2025", loc="left", weight="bold")


def forecast(ax, forecasts, limit):
    daily = forecasts.asfreq("D")
    observed = daily.peak / 1000
    ax.plot(daily.index, observed, color=BLUE, lw=1.45)
    ax.axhline(limit / 1000, color="#B83D37", ls="--", lw=1.3)
    ax.set_ylabel("Peak (GW)")
    ax.set_title("Observed evening peak, 2025", loc="left", weight="bold")
    ax.set_title(f"High demand ≥ {limit / 1000:.3f} GW", loc="right",
                 color="#B83D37", fontsize=10)
    ax.set_ylim(5 * (observed.min() // 5), 5 * (observed.max() // 5 + 1))
    ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
    ax.xaxis.set_major_locator(dates.MonthLocator())
    ax.xaxis.set_major_formatter(dates.DateFormatter("%b"))
    ax.tick_params(axis="x", labelsize=9)


def forecast_error(ax, forecasts):
    error = forecasts["RF correction MW"] - forecasts.peak
    bound = 500 * (int(error.abs().max() // 500) + 1)
    ax.set_ylim(-bound, bound)
    ax.axhline(0, color=NAVY, lw=0.9)
    for mask, color, label in [(error >= 0, GOLD, "Overestimate"),
                               (error < 0, TEAL, "Underestimate")]:
        values = error[mask]
        ax.vlines(values.index, 0, values, color=color, lw=1.2, label=label)
    ax.set_ylabel("Error (MW)")
    ax.set_title("Forest-adjusted forecast minus observed peak", loc="left",
                 weight="bold", fontsize=12)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False,
              ncol=2, fontsize=10, borderaxespad=0)


def bars(ax, metrics):
    names = [
        "Published",
        "Logistic",
        "Tree",
        "MLP",
        "Vote",
        "Default RF",
        "RF 0.50",
        "Selected RF",
    ]
    values = metrics.loc[names, "f1"]
    ax.grid(False)
    colors = [TEAL, "#B5CEDF", "#B5CEDF", "#B5CEDF", GOLD, "#B5CEDF", "#B5CEDF", BLUE]
    items = ax.barh(names, values, height=0.62, color=colors)
    ax.bar_label(items, fmt="%.3f", padding=3, fontsize=10)
    ax.set(xlim=(0, 1.14), xticks=[0, 0.25, 0.5, 0.75, 1])
    ax.invert_yaxis()
    ax.set_title("High-demand alerts  /  F1", loc="left", weight="bold")


def scatter(ax, ramps, limit):
    for steep, color, label in [
        (False, "#92BDDA", "Other days"),
        (True, GOLD, "Top 10% ramps"),
    ]:
        part = ramps.loc[ramps.steep == steep]
        ax.scatter(
            part.peak / 1000, part.net / 1000, s=27 if steep else 13, marker="D" if steep else "o", color=color, alpha=0.85, label=label
        )
    ax.axvline(limit / 1000, ls="--", color="#BB4343", lw=1.1)
    ax.set(xlabel="Evening demand peak (GW)", ylabel="Net load rise, 13:00 to 20:00 (GW)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Steep ramp or high demand?", loc="left", weight="bold")


def draw(forecasts, metrics, profile, ramps, cutoff, limit, ranking, stability):
    plot_diagnostics(metrics, ranking, stability)
    ramps = ramps.join(forecasts.peak)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    curves(ax[0, 0], profile)
    forecast(ax[0, 1], forecasts, limit)
    bars(ax[1, 0], metrics)
    scatter(ax[1, 1], ramps, limit)
    finish(fig, "dashboard")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    curves(ax[0], profile)
    scatter(ax[1], ramps, limit)
    finish(fig, "solar")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 4.45), layout="constrained")
    forecast(axes[0], forecasts, limit)
    forecast_error(axes[1], forecasts)
    finish(fig, "demand")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    bars(a, metrics)
    curve = pd.read_csv(RESULTS / "validation.csv")
    for field, color in zip(["precision", "recall", "f1"], [BLUE, GOLD, TEAL]):
        b.plot(curve.cutoff, curve[field], {"precision": "--", "recall": ":", "f1": "-"}[field], lw=2.1, color=color, label=field.title())
    b.axvline(cutoff, ls="--", color="#BB4343")
    b.set(xlabel="Alert probability cutoff", ylim=(0, 1.05), xlim=(0, 1))
    b.set_xticks([0, 0.2, 0.4, cutoff, 0.8, 1])
    b.set_yticks([0, 0.25, 0.5, 0.75, 1])
    b.set_title("Threshold choice  /  2024", loc="left", weight="bold")
    b.legend(frameon=False, fontsize=9)
    finish(fig, "alerts")


def plot_diagnostics(metrics, ranking, stability):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for axis, method in zip(axes, ["Published", "Vote", "Selected RF"]):
        score = metrics.loc[method]
        counts = [[score.tn, score.fp], [score.fn, score.tp]]
        axis.grid(False)
        axis.imshow([[0, 1], [1, 0]], cmap="Blues", vmin=-0.4, vmax=3)
        for row, values in enumerate(counts):
            for col, value in enumerate(values):
                axis.text(
                    col,
                    row,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=18,
                    weight="bold",
                    color=NAVY,
                )
        axis.set(
            xticks=[0, 1],
            xticklabels=["Normal", "High"],
            xlabel="Predicted",
            yticks=[0, 1],
            yticklabels=["Normal", "High"],
            ylabel="Actual",
            title=method,
        )
    finish(fig, "confusion")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    leaders = ranking.head(5).iloc[::-1]
    bars = left.barh(leaders.feature.str.replace("_", " "), leaders.mean_f1_loss, color=BLUE)
    left.bar_label(bars, fmt="%.3f", padding=4)
    left.set(
        xlim=(-0.02, 1),
        title="F1 loss after shuffling one input",
        xlabel="Mean loss over 10 shuffles",
    )
    right.set_xticks(stability.seed)
    right.plot(stability.seed, stability.f1, "o-", color=TEAL)
    right.axhline(
        metrics.loc["Published", "f1"], ls="--", color=GOLD, label="Published forecast"
    )
    right.set(
        title="Fixed forest settings, different seeds", xlabel="Random seed", ylabel="Test F1"
    )
    right.legend(loc="best", frameon=False)
    finish(fig, "diagnostics")
