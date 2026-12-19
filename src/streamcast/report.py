# src/streamcast/report.py
"""The whole project in one command: contest, choice, one final test, explanation."""

import argparse
import textwrap
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, never open a window

import numpy as np
import pandas as pd

from streamcast.choose import MIN_GAIN, compare, pick, summarize, time_folds
from streamcast.data import load_warehouse, split_by_time
from streamcast.evaluate import by_group, explain, metrics, plot_importance, plot_predictions
from streamcast.features import build_features
from streamcast.forecast import past_misses, with_range
from streamcast.models import SIMPLEST_FIRST, make_model
from streamcast.tune import tune

FEATURE_NOTES = {
    "episode": "the episode number in the title (#12)",
    "days_since_last": "days since the talent's previous stream",
    "streams_7d": "streams by the talent in the last 7 days",
    "last_log": "views on the talent's latest stream",
    "recent_log": "average views over the talent's last 10 streams",
    "topic_log": "average views over their last 10 streams on this topic",
    "hour": "start time of day",
    "weekend_hour": "start time of day, on weekends only",
    "is_weekend": "Saturday or Sunday",
    "is_collab": "the title says collab",
    "is_event": "the title says birthday, anniversary, 3D live...",
    "channel_name": "which talent",
    "topic_id": "what the stream is about (a game, singing, talk...)",
}
KINDS = {
    "is_event": {0: "ordinary streams", 1: "event streams (birthday, anniversary...)"},
    "is_collab": {0: "solo streams", 1: "collab streams"},
    "is_weekend": {0: "weekday streams", 1: "weekend streams"},
}
FEW = 30  # a group smaller than this is too small to read much into


def say(text: str) -> None:
    """Print a short explanation, wrapped and indented under its heading."""
    print(textwrap.fill(text, width=96, initial_indent="   ", subsequent_indent="   "))


def show(table: pd.DataFrame) -> None:
    print(textwrap.indent(table.to_string(), "   "))


def run(df: pd.DataFrame, out: Path, trials: int = 0) -> str:
    """Print the report, save charts and the model. Returns the chosen model's name."""
    out.mkdir(parents=True, exist_ok=True)
    X, y = build_features(df), np.log(df["target"])
    old, new = split_by_time(df)
    X_old, y_old = X.loc[old.index], y[old.index]
    folds = time_folds()

    print("STREAMCAST: how many views will a planned stream get?")
    say(
        "Each forecast is made a day before the stream, from the talent's own history. "
        "This report picks the best way to forecast, tests it once on streams it has never "
        "seen, and says whether it is worth using."
    )
    print()
    print("1. DATA")
    say(f"{len(df):,} past streams from {df['channel_name'].nunique()} talents, in time order.")
    say(f"The older {len(old):,} are used to learn from and to choose a model.")
    say(
        f"The newest {len(new):,} (from {new['start'].min():%Y-%m-%d}) are held back for one "
        "final test."
    )
    print()

    settings = {}
    if trials:
        settings = {name: tune(name, X_old, y_old, folds, trials) for name in SIMPLEST_FIRST[1:]}
    scores = compare(X_old, y_old, folds, settings=settings)
    chosen = pick(scores)
    s = summarize(scores)
    periods = len(scores)
    print(f"2. CONTEST: which way of forecasting is best? ({periods} past periods)")
    say(
        f"Each model learns from older streams and forecasts the next period, {periods} times "
        "over. The table scores those forecasts. Models are listed from simplest to most complex."
    )
    show(pd.DataFrame({
        "score (log gap)": s["error"].map("{:.3f}".format),
        "worse than best": s["vs_best"].map("{:+.1%}".format),
        "gap noise (+/-)": s["gap_se"].map("{:.3f}".format),
        "periods won": s["folds_won"].map(lambda n: f"{n} of {periods}"),
    }))  # fmt: skip
    miss = s.loc[chosen, "error"]
    say(
        "score (log gap): the average gap between forecast and real views, on a log scale, so a "
        "miss of 20% counts the same for a small stream and a big one. 0 would be perfect and "
        f"lower is better. For {chosen}, {miss:.3f} means a typical forecast is off by a factor "
        f"of {np.exp(miss):.2f}: about {np.expm1(miss):.0%} too high or {1 - np.exp(-miss):.0%} "
        "too low."
    )
    say("worse than best: how much bigger each model's score is than the best model's.")
    say(
        "gap noise: how much that difference jumps around from one period to the next, so a "
        "gain smaller than this could be luck."
    )
    say("periods won: in how many of the periods the model had the smallest miss.")
    say(
        f"rule: a more complex model replaces a simpler one only if it is "
        f"better by a real margin and by at least {MIN_GAIN:.0%}. Otherwise the "
        "simpler model stays."
    )
    print(f"   chosen: {chosen} {settings.get(chosen, '')}".rstrip() + "\n")

    model = make_model(chosen, **settings.get(chosen, {}))
    misses = past_misses(model, X_old, y_old, folds)
    model.fit(X_old, y_old)
    log_forecast = model.predict(X.loc[new.index])
    baseline = make_model("recent_average").fit(X_old, y_old).predict(X.loc[new.index])
    actual, predicted = new["target"], np.exp(log_forecast)
    ours, usual = metrics(actual, predicted), metrics(actual, np.exp(baseline))
    print(f"3. FINAL TEST: the {len(new):,} newest streams")
    say(
        "The chosen model is compared with the baseline, which forecasts the talent's average "
        "over their last 10 streams."
    )
    labels = {
        "Score (log gap)": "log_error",
        "Middle forecast is off by": "typical_error",
        "Forecasts within 25% of real": "within_25pct",
        "Average miss in views": "mae",
        "Total forecast vs total real": "total_bias",
    }
    fmt = {
        "log_error": "{:.3f}",
        "typical_error": "{:.1%}",
        "within_25pct": "{:.0%}",
        "mae": "{:,.0f}",
        "total_bias": "{:+.1%}",
    }
    show(pd.DataFrame({
        "chosen model": {k: fmt[v].format(ours[v]) for k, v in labels.items()},
        "baseline": {k: fmt[v].format(usual[v]) for k, v in labels.items()},
    }))  # fmt: skip
    say("Score (log gap): the same score as in section 2, lower is better")
    say(
        "Middle forecast is off by: line up all the forecasts from closest to furthest. The one "
        "in the middle is off by this share of the real views (too high or too low). Lower is "
        "better."
    )
    say(
        "Forecasts within +-25% of real: the share of streams where the forecast landed within a "
        "quarter of the real views. Higher is better."
    )
    say(
        "Average miss in views: the average gap in views. Big streams weigh more here, so it "
        "can look worse than the score suggests. Lower is better."
    )
    say(
        "Total forecast vs total real: whether the forecasts add up to too few (minus) or too "
        "many (plus) views overall. 0% means no lean either way."
    )
    print()
    ranges = with_range(log_forecast, misses)
    inside = actual.reset_index(drop=True).between(ranges["low"], ranges["high"])
    luck = 2 * np.sqrt(0.8 * 0.2 / len(new)) * 100
    say(
        "Ranges: each forecast comes with a low-high range meant to hold the real result 80% of "
        f"the time. It did for {inside.mean():.0%} of these streams. With {len(new):,} streams, "
        f"a result within about {luck:.0f} points of 80% is luck."
    )
    print()

    if chosen == "recent_average":
        verdict = "no model earned its place. Use the baseline and get more data"
    elif ours["log_error"] < usual["log_error"]:
        verdict = "better than the baseline"
    else:
        verdict = "NO better than the baseline. Don't use it"
    print(f"   Final verdict: {verdict}")
    say(
        f"(chosen model score: {ours['log_error']:.3f} vs. baseline score:{usual['log_error']:.3f})"
    )
    print()

    print("4. WHERE IT STRUGGLES: how far off the middle forecast is, by kind of stream")
    for column, names in KINDS.items():
        for value, row in by_group(actual, predicted, X.loc[new.index, column]).iterrows():
            few = "   (too few to trust)" if row["streams"] < FEW else ""
            print(
                f"   {names[int(value)]:<42} {row['typical_error']:>6.1%}"
                f"   {row['streams']:>4.0f} streams{few}"
            )

    plot_predictions(actual, predicted, str(out / "predictions.png"))
    if "prepare" in model.named_steps:
        why = explain(model, X.loc[new.index], background=X_old)
        plot_importance(why, str(out / "importance.png"))
        push = pd.Series(np.abs(why.values).mean(axis=0), why.feature_names).nlargest(5)
        print("\n5. WHAT IT RELIES ON: the five features that move the forecast most")
        say(
            "Average push: how much a feature typically raises or lowers a forecast, up or down "
            "(measured with SHAP values)."
        )
        for name, value in push.items():
            print(f"   {name:<14} {np.expm1(value):>4.0%}   {FEATURE_NOTES.get(name, '')}")

    # the recipe is settled, so the model we keep may learn from every stream
    final = make_model(chosen, **settings.get(chosen, {})).fit(X, y)
    # no stream data goes in the file: forecasting needs history, which the user loads themselves
    joblib.dump({"model": final, "misses": misses}, out / "model.joblib")
    print(f"\nSaved to {out}/")
    say(
        "predictions.png: real views against the forecast for each final-test stream. "
        "The red line is a perfect forecast."
    )
    say("importance.png: SHAP value importance chart.")
    say("model.joblib: the chosen model.")
    return chosen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Choose, test and explain the views model.")
    parser.add_argument("--db", default="../holoclient/holo.duckdb", help="the Week 2 warehouse")
    parser.add_argument(
        "--trials", type=int, default=0, help="Optuna trials per model, 0 = defaults"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    run(load_warehouse(args.db), args.out, args.trials)


if __name__ == "__main__":
    main()
