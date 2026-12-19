# streamcast

Forecast how many views a live stream will get, a day before it starts, using only
the talent's own history. Built on the DuckDB warehouse that
[holoclient](https://github.com/Tomatoooooooo/holoclient) fills with Holodex and YouTube data.

One command picks the best model, tests it once on streams it has never seen, says
whether it beats a simple baseline, and saves charts plus the fitted model.

## How it works

1. **Load** past streams from the warehouse (see [Data](#data-and-holoclient)).
2. **Split by time.** The newest 60 days (or a fifth of the time covered, if that is
   shorter) are held back for one final test. Everything older is used to learn and
   to choose a model.
3. **Features** ([features.py](src/streamcast/features.py)). Each stream gets what was
   known 24 hours before it started: the talent's average over their last 10 streams,
   the same for the topic, views on their latest stream, days since it, streams in
   the last 7 days, start hour (Japan time), weekend, collab and event flags (from
   the title), episode number, talent and topic. A past result only counts once that
   stream has ended, so nothing leaks from the future.
4. **Contest** ([choose.py](src/streamcast/choose.py)). Five models, simplest first:
   `recent_average` (the baseline), `tree`, `ridge`, `forest`, `lightgbm`. Each is
   scored on 5 expanding-window time folds (learn on the past, forecast the next
   block). The score is the average gap between forecast and real views on a log
   scale.
5. **Pick by a rule set in advance.** A more complex model replaces a simpler one
   only if its gain is bigger than the noise *and* at least 3% (`MIN_GAIN`).
6. **Final test** on the held-back streams against the baseline.
7. **Save** the chosen recipe refit on *every* stream to `model.joblib`.

Optionally, `--trials N` first tunes each model with Optuna on the same time folds.

## Setup

```
uv sync
```

Needs Python 3.14+. The warehouse must already exist (see below).

## Run it

From this folder:

```
uv run streamcast
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--db PATH` | `../holoclient/holo.duckdb` | The DuckDB warehouse to read |
| `--trials N` | `0` | Optuna trials per model. `0` uses the built-in settings |
| `--out DIR` | `results` | Where the charts and model are written |

```
uv run streamcast --trials 40 --out results_tuned
uv run streamcast --db D:/data/holo.duckdb
```

Run the tests with `uv run pytest`. They use made-up streams generated in
[tests/conftest.py](tests/conftest.py), so they need neither the warehouse nor any real
data.

### Changing the seeds

There is no `--seed` option. Randomness is fixed in two places, so a rerun on the
same data gives identical results:

- [models.py:79](src/streamcast/models.py#L79): `random_state=0`, applied to every
  model that accepts one (tree, ridge, forest, lightgbm).
- [tune.py:48](src/streamcast/tune.py#L48): `TPESampler(seed=0)`, the Optuna search
  (only used with `--trials`).

## Data and holoclient

streamcast never calls an API. It reads the DuckDB file that
[holoclient](https://github.com/Tomatoooooooo/holoclient) builds, opened read-only, from
**`../holoclient/holo.duckdb`**. That path is relative to where you run the command,
so keep the two projects side by side and run from the streamcast folder (or pass
`--db`).

Refresh the data first (from the holoclient folder):

```
uv run --env-file .env holoclient refresh --channel <CHANNEL_ID> --db holo.duckdb
```

Close `holoclient view` before a refresh, and don't refresh while a report runs.

[data.py](src/streamcast/data.py) joins the warehouse's `streams` and `video_stats`
tables and keeps streams that:

- have `status = 'past'` and really went live (`start_actual` is set),
- are not `shorts` or `membersonly` topics,
- are at least **14 days old** when their view count was fetched, so the count has
  settled.

The target is `view_count`. Rows with no start time or a non-positive count, and
duplicate ids, are dropped, and the rest are sorted by time.

## Data and credits

This repository contains **no stream data**. The tests use made-up streams, and the saved
model holds no titles or view counts. You pull your own data with holoclient, using your
own API keys, and you are responsible for following the terms of the services it uses:

- [Holodex](https://holodex.net/) supplies stream listings
  ([API terms](https://docs.holodex.net/), under LICENSE).
- The [YouTube Data API](https://developers.google.com/youtube/terms/developer-policies)
  supplies view counts. Its policies limit how long API data may be stored (30 days
  for most of it) and bar redistributing it, so refresh your warehouse and don't publish
  it.

The charts in [results/](results/) are derived from one such run. This project is not
affiliated with Holodex, YouTube or Hololive.

## Example output

```
STREAMCAST: how many views will a planned stream get?
   Each forecast is made a day before the stream, from the talent's own history. This report
   picks the best way to forecast, tests it once on streams it has never seen, and says whether
   it is worth using.

1. DATA
   7,687 past streams from 10 talents, in time order.
   The older 7,291 are used to learn from and to choose a model.
   The newest 396 (from 2026-10-05) are held back for one final test.

2. CONTEST: which way of forecasting is best? (5 past periods)
   Each model learns from older streams and forecasts the next period, 5 times over. The table
   scores those forecasts. Models are listed from simplest to most complex.
                  score (log gap) worse than best gap noise (+/-) periods won
   recent_average           0.469          +25.6%           0.014      0 of 5
   tree                     0.400           +7.0%           0.013      0 of 5
   ridge                    0.391           +4.7%           0.008      0 of 5
   forest                   0.374           +0.0%           0.000      3 of 5
   lightgbm                 0.375           +0.5%           0.004      2 of 5
   (explanations of each column are printed here)
   chosen: forest

3. FINAL TEST: the 396 newest streams
                                chosen model baseline
   Score (log gap)                     0.337    0.335
   Middle forecast is off by           25.5%    25.0%
   Forecasts within 25% of real          49%      50%
   Average miss in views             133,058  138,200
   Total forecast vs total real       -14.3%    -5.8%
   (explanations of each row are printed here)

   Ranges: each forecast comes with a low-high range meant to hold the real result 80% of the
   time. It did for 83% of these streams. With 396 streams, a result within about 4 points of
   80% is just luck.

   Final verdict: NO better than the baseline. Don't use it
   (chosen model score: 0.337 vs. baseline score:0.335)

4. WHERE IT STRUGGLES: how far off the middle forecast is, by kind of stream
   event streams (birthday, anniversary...)    37.9%      8 streams   (too few to trust)
   ordinary streams                            24.9%    388 streams
   collab streams                              47.9%      7 streams   (too few to trust)
   solo streams                                25.2%    389 streams
   weekday streams                             26.5%    266 streams
   weekend streams                             24.5%    130 streams

5. WHAT IT RELIES ON: the five features that move the forecast most
   topic_log       28%   average views over their last 10 streams on this topic
   recent_log      20%   average views over the talent's last 10 streams
   last_log         6%   views on the talent's latest stream
   topic_id         4%   what the stream is about (a game, singing, talk...)
   hour             2%   start time of day

Saved to results/
```

**Reading it:** the forest won the contest, but on the final test it did not beat the
baseline (0.337 against 0.335), so on this data the simple 10-stream average is just
as good. Treat the model as no better than the baseline until more data says
otherwise.

## Outputs

Written to `--out` (default [results/](results/)):

- [results/predictions.png](results/predictions.png): real against forecast views
  for each final-test stream. The red line is a perfect forecast.
- [results/importance.png](results/importance.png): SHAP importance, the average
  push of each feature on the forecast.
- `results/model.joblib`: the chosen model, refit on all streams, with its past misses
  (they set the forecast ranges). It holds no stream data. It is not in this repo (it
  is about 85 MB and git-ignored), so run `uv run streamcast` to create it. Forecasting
  also needs a stream history, which you load from your own warehouse.

![Forecast and result](results/predictions.png)
![What the model relies on](results/importance.png)

## Forecasting planned streams

Load the saved model and pass the streams you've announced. `planned` needs
`title`, `channel_name`, `topic_id` and `start`:

```python
import joblib
import pandas as pd
from streamcast.data import load_warehouse
from streamcast.forecast import forecast

saved = joblib.load("results/model.joblib")  # only load files you made yourself
history = load_warehouse()  # the past streams the features are built from
planned = pd.DataFrame(
    {
        "title": ["#12 Minecraft"],
        "channel_name": ["<a talent in the warehouse>"],
        "topic_id": ["Minecraft"],
        "start": [pd.Timestamp("2026-12-25 21:00", tz="Asia/Tokyo")],
    }
)
print(forecast(saved["model"], saved["misses"], history, planned))
```

It returns `low`, `forecast` and `high` views per stream, where the range held for
80% of past forecasts.

## Layout

| File | Role |
| --- | --- |
| [data.py](src/streamcast/data.py) | Load from the warehouse, split by time |
| [features.py](src/streamcast/features.py) | Build the day-ahead features |
| [models.py](src/streamcast/models.py) | The five candidate models |
| [choose.py](src/streamcast/choose.py) | Time folds, contest and pick rule |
| [tune.py](src/streamcast/tune.py) | Optuna search (`--trials`) |
| [evaluate.py](src/streamcast/evaluate.py) | Metrics, groups, SHAP, charts |
| [forecast.py](src/streamcast/forecast.py) | Ranges and forecasts for planned streams |
| [report.py](src/streamcast/report.py) | The command that ties it together |
