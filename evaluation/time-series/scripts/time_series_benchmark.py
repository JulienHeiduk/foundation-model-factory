"""
Time Series Benchmark — Timestral, Chronos-3 and TimesFM 3.0 on Data They Have Never Seen

Requirements: uv sync --group time-series   (on Windows, see README.md for CUDA torch)
Models: HuggingFace, ~3.5 GB in total. TimesFM 3.0 weights are for non-commercial use only.
Hardware: NVIDIA GPU with ~4 GB of free VRAM

The three models each claim the first place on the same public benchmarks. Here they
forecast December 2026, a period that starts after the last of their weights was
published, so none of them can have been trained on the answers.
"""

import gc
import logging
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoETS, SeasonalNaive
from timesfm3 import ModelConfig, TimesFM3Evaluator
from timestral import TimestralForecaster

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "hourly_series.csv.gz"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HORIZON = 168                  # 7 days of hourly values
CONTEXT = 2048                 # hours of history the foundation models read (12 weeks)
STATS_CONTEXT = 1344           # 8 weeks for the statistical models, which get slow beyond
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BATCH = 36                     # one start date = 36 series
STATS_JOBS = 8                 # CPU processes for the statistical models

# One forecast per day, each covering the next 7 days. The last one ends on December 27.
ORIGINS = pd.date_range("2026-12-01", "2026-12-21", freq="D")

# What "same as last time" means: last week for human activity, yesterday for weather
SEASON = {"electricity": 168, "wikipedia": 168, "temperature": 24}

FOUNDATION_MODELS = {
    "Timestral 28M": ("timestral", "mistralai/Timestral-28M"),
    "Timestral 209M": ("timestral", "mistralai/Timestral-209M"),
    "Chronos-3 small 156M": ("chronos", "amazon/chronos-3-small"),
    "Chronos-3 base 473M": ("chronos", "amazon/chronos-3-base"),
    "TimesFM 3.0 330M": ("timesfm", "google/timesfm-3.0-pytorch"),
}
BASELINES = ["Seasonal naive", "AutoETS", "MSTL"]


# ---------------------------------------------------------------------------
# Helpers: data
# ---------------------------------------------------------------------------


def load_data():
    return pd.read_csv(DATA_FILE, index_col="time", parse_dates=True)


def make_tasks(data, context=CONTEXT):
    """Every (start date, series) pair: the history a model may read, and the answer."""
    tasks = []
    for origin in ORIGINS:
        start = data.index.get_loc(origin)
        for name in data.columns:
            values = data[name].to_numpy(dtype=np.float32)
            tasks.append({
                "origin": origin,
                "series": name,
                "domain": name.split("/")[0],
                "history": values[start - context:start],
                "future": values[start:start + HORIZON],
            })
    return tasks


# ---------------------------------------------------------------------------
# Helpers: one interface for all models
# ---------------------------------------------------------------------------


def load_foundation_model(name, device=DEVICE, together=1):
    """Return predict(histories) -> array (series, hours, 9 quantiles).

    Each library keeps its own accuracy defaults, with two exceptions that would make the
    comparison wrong: every series is forecast alone, and temperatures may go below zero.
    `together` is the number of consecutive series forecast jointly (section 9).
    """
    family, repo = FOUNDATION_MODELS[name]

    def group(histories):
        """(series, hours) -> (groups, series forecast together, hours)"""
        return np.stack(histories).reshape(-1, together, len(histories[0]))

    if family == "timestral":
        model = TimestralForecaster.from_pretrained(repo, device=device)

        def predict(histories):
            forecast = model.forecast(group(histories), HORIZON, clip_nonnegative=False)
            return np.concatenate(np.stack([as_numpy(forecast.quantile(q)) for q in QUANTILES], axis=-1))

    elif family == "chronos":
        model = Chronos3Pipeline.from_pretrained(repo, device_map=device, dtype=torch.float32)

        def predict(histories):
            # cross_learning is on by default and lets the series of a batch see each other.
            # With several start dates in a batch, that would leak the future.
            quantiles, _ = model.predict_quantiles(
                group(histories), HORIZON, QUANTILES, batch_size=BATCH, cross_learning=False, clip_nonnegative=False
            )
            return np.concatenate([as_numpy(q) for q in quantiles])

    else:
        model = TimesFM3Evaluator(ModelConfig(checkpoint_path=repo, per_core_batch_size=BATCH // together, device=device))

        def predict(histories):
            outputs = model.predict_batch(list(group(histories)), HORIZON, make_positive=False)
            return np.concatenate([output.quantiles for output in outputs])

    return predict


def as_numpy(x):
    return x.float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_baseline(name, tasks):
    """Fit a classical model on every history. The same nine quantiles come out."""
    predictions = [None] * len(tasks)
    for season in sorted(set(SEASON.values())):
        rows = [i for i, task in enumerate(tasks) if SEASON[task["domain"]] == season]
        model = {
            "Seasonal naive": SeasonalNaive(season_length=season),
            "AutoETS": AutoETS(season_length=24),  # ETS cannot handle a season of 168
            "MSTL": MSTL(season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN")),
        }[name]
        frame = pd.concat([
            pd.DataFrame({"unique_id": i, "ds": np.arange(STATS_CONTEXT), "y": tasks[i]["history"][-STATS_CONTEXT:]})
            for i in rows
        ])
        output = StatsForecast(models=[model], freq=1, n_jobs=STATS_JOBS).forecast(df=frame, h=HORIZON, level=[20, 40, 60, 80])
        column = [c for c in output.columns if c not in ("unique_id", "ds") and "-lo-" not in c and "-hi-" not in c][0]
        columns = [f"{column}-lo-{level}" for level in (80, 60, 40, 20)] + [column] + [f"{column}-hi-{level}" for level in (20, 40, 60, 80)]
        for i, group in output.groupby("unique_id"):
            predictions[i] = group.sort_values("ds")[columns].to_numpy()
    return np.stack(predictions)


# ---------------------------------------------------------------------------
# Helpers: scores
# ---------------------------------------------------------------------------


def score(tasks, predictions):
    """One row per forecast, for the first day and for the whole week.

    mase      error of the median, divided by the usual error of "same as last time"
    sql       the same idea for all nine quantiles: rewards honest uncertainty
    coverage  share of the true values inside the 80% interval (ideal: 80%)
    """
    q = np.array(QUANTILES)
    rows = []
    for task, prediction in zip(tasks, predictions):
        history, season = task["history"][-STATS_CONTEXT:], SEASON[task["domain"]]
        scale = np.abs(history[season:] - history[:-season]).mean()
        error = task["future"][:, None] - prediction
        pinball = 2 * np.maximum(q * error, (q - 1) * error).mean(axis=1)
        inside = (task["future"] >= prediction[:, 0]) & (task["future"] <= prediction[:, -1])
        for label, hours in (("24h", 24), ("7d", HORIZON)):
            rows.append({
                "origin": task["origin"], "series": task["series"], "domain": task["domain"], "horizon": label,
                "mase": np.abs(error[:hours, 4]).mean() / scale,
                "sql": pinball[:hours].mean() / scale,
                "coverage": inside[:hours].mean(),
            })
    return pd.DataFrame(rows)


@lru_cache(maxsize=None)
def benchmark(name, context=CONTEXT, together=1):
    """Run one model on every task. Returns its scores, seconds per 1000 forecasts, and peak VRAM."""
    tasks = make_tasks(load_data(), context)
    if name in BASELINES:
        start = time.perf_counter()
        predictions = run_baseline(name, tasks)
        return score(tasks, predictions), (time.perf_counter() - start) / len(tasks) * 1000, 0.0

    free_memory()
    predict = load_foundation_model(name, together=together)
    predict([task["history"] for task in tasks[:BATCH]])  # warm-up, not timed
    start = time.perf_counter()
    predictions = np.concatenate([
        predict([task["history"] for task in tasks[i:i + BATCH]]) for i in range(0, len(tasks), BATCH)
    ])
    seconds = time.perf_counter() - start
    memory = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    del predict
    free_memory()
    return score(tasks, predictions), seconds / len(tasks) * 1000, memory


def average(scores, metric):
    """Mean per domain, then the mean of the three domains."""
    table = scores.groupby(["horizon", "domain"])[metric].mean().unstack()
    table["all"] = table.mean(axis=1)
    return table


# ---------------------------------------------------------------------------
# 1. The Data
# ---------------------------------------------------------------------------


def demo_the_data():
    print("=== 1. The Data ===\n")

    data = load_data()
    print(f"{data.shape[1]} hourly series, from {data.index[0]} to {data.index[-1]}")
    for domain, names in data.columns.groupby(data.columns.str.split("/").str[0]).items():
        print(f"  {domain:<13}{', '.join(n.split('/')[1] for n in names)}")

    tasks = make_tasks(data)
    print(f"\n{len(ORIGINS)} start dates x {data.shape[1]} series = {len(tasks)} forecasts of {HORIZON} hours")
    print(f"First: {ORIGINS[0]:%d %B %Y}. Last value to predict: {ORIGINS[-1] + pd.offsets.Hour(HORIZON - 1)}\n")


# ---------------------------------------------------------------------------
# 2. Simple Baselines
# ---------------------------------------------------------------------------


def demo_simple_baselines():
    print("=== 2. Simple Baselines ===\n")

    print(f"{'MASE, 7 days':<24}{'electricity':>13}{'temperature':>13}{'wikipedia':>11}{'all':>8}")
    for name in BASELINES:
        row = average(benchmark(name)[0], "mase").loc["7d"]
        print(f"{name:<24}{row['electricity']:>13.2f}{row['temperature']:>13.2f}{row['wikipedia']:>11.2f}{row['all']:>8.2f}")
    print()


# ---------------------------------------------------------------------------
# 3. A First Forecast
# ---------------------------------------------------------------------------


def demo_a_first_forecast():
    print("=== 3. A First Forecast ===\n")

    task = next(t for t in make_tasks(load_data()) if t["series"] == "electricity/bretagne")
    predict = load_foundation_model("Timestral 28M")
    forecast = predict([task["history"]])[0]
    print(f"{task['series']}, forecast made on {task['origin']:%d %B %Y}, in MW\n")
    print(f"{'hour':<8}{'10%':>8}{'median':>8}{'90%':>8}{'actual':>8}")
    for hour in range(0, 24, 4):
        print(f"{hour:<8}{forecast[hour, 0]:>8.0f}{forecast[hour, 4]:>8.0f}{forecast[hour, 8]:>8.0f}{task['future'][hour]:>8.0f}")
    print()
    del predict
    free_memory()


# ---------------------------------------------------------------------------
# 4. Accuracy
# ---------------------------------------------------------------------------


def demo_accuracy():
    print("=== 4. Accuracy ===\n")

    for horizon in ("24h", "7d"):
        print(f"{'MASE, ' + horizon:<24}{'electricity':>13}{'temperature':>13}{'wikipedia':>11}{'all':>8}")
        for name in [*BASELINES, *FOUNDATION_MODELS]:
            row = average(benchmark(name)[0], "mase").loc[horizon]
            print(f"{name:<24}{row['electricity']:>13.3f}{row['temperature']:>13.3f}{row['wikipedia']:>11.3f}{row['all']:>8.3f}")
        print()


# ---------------------------------------------------------------------------
# 5. Is the Difference Real?
# ---------------------------------------------------------------------------


def demo_is_the_difference_real():
    print("=== 5. Is the Difference Real? ===\n")

    # The same scores, week by week: a real advantage should not depend on the week
    print(f"{'MASE, 7d, by start date':<24}{'Dec 1-7':>10}{'Dec 8-14':>10}{'Dec 15-21':>11}")
    for name in ["MSTL", *FOUNDATION_MODELS]:
        scores = benchmark(name)[0].query("horizon == '7d'")
        weeks = scores.groupby([(scores["origin"] - ORIGINS[0]).dt.days // 7, "domain"])["mase"].mean().groupby(level=0).mean()
        print(f"{name:<24}{weeks[0]:>10.3f}{weeks[1]:>10.3f}{weeks[2]:>11.3f}")

    # Head to head: on how many of the 36 series is the row better than the column?
    names = list(FOUNDATION_MODELS)
    means = {n: benchmark(n)[0].query("horizon == '7d'").groupby("series")["mase"].mean() for n in ["MSTL", *names]}
    print("\nSeries won out of 36 (row against column, 7 days)")
    print(f"{'':<24}" + "".join(f"{n if n in BASELINES else n.split()[0] + ' ' + n.split()[-1]:>16}" for n in means))
    for a in names:
        print(f"{a:<24}" + "".join(f"{'-' if a == b else (means[a] < means[b]).sum():>16}" for b in means))
    print()


# ---------------------------------------------------------------------------
# 6. Uncertainty
# ---------------------------------------------------------------------------


def demo_uncertainty():
    print("=== 6. Uncertainty ===\n")

    print(f"{'':<24}{'SQL 24h':>9}{'SQL 7d':>9}{'80% interval, 24h':>20}{'80% interval, 7d':>19}")
    for name in [*BASELINES, *FOUNDATION_MODELS]:
        sql, coverage = (average(benchmark(name)[0], metric)["all"] for metric in ("sql", "coverage"))
        print(f"{name:<24}{sql['24h']:>9.3f}{sql['7d']:>9.3f}{coverage['24h']:>20.0%}{coverage['7d']:>19.0%}")
    print()


# ---------------------------------------------------------------------------
# 7. Speed and Memory
# ---------------------------------------------------------------------------


def demo_speed_and_memory():
    print("=== 7. Speed and Memory ===\n")

    print(f"{'':<24}{'seconds per 1000 forecasts':>28}{'peak VRAM (GB)':>16}")
    for name in [*BASELINES, *FOUNDATION_MODELS]:
        _, seconds, memory = benchmark(name)
        print(f"{name:<24}{seconds:>28.1f}{memory if memory else '-':>16{'.2f' if memory else ''}}")
    print(f"\nBaselines: {STATS_JOBS} CPU processes. Foundation models: {DEVICE}, batches of {BATCH}.\n")


# ---------------------------------------------------------------------------
# 8. How Much History?
# ---------------------------------------------------------------------------


def demo_how_much_history():
    print("=== 8. How Much History? ===\n")

    contexts = (1344, 2048, 8192)
    print(f"{'MASE, 7 days':<24}" + "".join(f"{f'{c} hours':>13}" for c in contexts))
    for name in ("Timestral 209M", "Chronos-3 small 156M", "TimesFM 3.0 330M"):
        values = [average(benchmark(name, c)[0], "mase").loc["7d", "all"] for c in contexts]
        print(f"{name:<24}" + "".join(f"{v:>13.3f}" for v in values))
    print()


# ---------------------------------------------------------------------------
# 9. Forecasting Series Together
# ---------------------------------------------------------------------------


def demo_forecasting_series_together():
    print("=== 9. Forecasting Series Together ===\n")

    # The 12 series of a domain in one call, all with the same start date: no leak
    print(f"{'':<24}{'MASE 24h':>10}{'together':>10}{'MASE 7d':>11}{'together':>10}")
    for name in FOUNDATION_MODELS:
        alone, together = (average(benchmark(name, together=n)[0], "mase")["all"] for n in (1, 12))
        print(f"{name:<24}{alone['24h']:>10.3f}{together['24h']:>10.3f}{alone['7d']:>11.3f}{together['7d']:>10.3f}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    demo_the_data()
    demo_simple_baselines()
    demo_a_first_forecast()
    demo_accuracy()
    demo_is_the_difference_real()
    demo_uncertainty()
    demo_speed_and_memory()
    demo_how_much_history()
    demo_forecasting_series_together()
    print("All demos completed!")


if __name__ == "__main__":
    main()
