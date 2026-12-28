# Time Series Benchmark — Timestral, Chronos-3 and TimesFM 3.0

**Time series foundation models** forecast a series they have never seen, without any training. Mistral, Amazon and Google each released one in the second half of 2026, and each claims the first place on the same public benchmarks (GIFT-Eval, TIME, fev-bench). This benchmark compares them on **December 2026**, which starts after the last of their weights was published (November 30), so none of them can have been trained on the answers.

> **Licences.** The [TimesFM 3.0 weights](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE) are for **non-commercial, non-production use only**. The [Timestral weights](https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE) exclude companies with more than $20 million of monthly revenue. Chronos-3 is Apache 2.0.

## What we measured

36 hourly series (electricity demand of French regions, Wikipedia page views, temperatures of 12 cities), one forecast per day from December 1 to 21, each covering 7 days: 756 forecasts per model, from 12 weeks of history. RTX 2070 Super (8 GB).

**MASE** is the error divided by the usual error of "same as last time", and **SQL** is the same idea for the whole range of a forecast. Lower is better.

| Model | MASE, 24 h | MASE, 7 days | SQL, 7 days | Seconds per 1000 forecasts | Peak VRAM |
|---|---|---|---|---|---|
| Seasonal naive | 1.174 | 1.348 | 1.263 | 11 (CPU) | - |
| AutoETS | 1.223 | 1.571 | 2.002 | 193 (CPU) | - |
| MSTL | 0.875 | 1.346 | 1.366 | 100 (CPU) | - |
| Timestral 28M | 0.631 | 1.080 | 0.871 | **3** | **0.18 GB** |
| Timestral 209M | 0.616 | **1.052** | **0.850** | 12 | 0.98 GB |
| Chronos-3 small (156M) | 0.623 | 1.070 | 0.865 | 12 | 0.84 GB |
| Chronos-3 base (473M) | **0.615** | 1.078 | 0.871 | 41 | 2.18 GB |
| TimesFM 3.0 (330M) | 0.644 | 1.077 | 0.872 | 43 | 1.48 GB |

- **All five beat the classical methods**, with about 30% less error than the best baseline over 24 hours and 20% over 7 days. They win in each of the three weeks.
- **There is no clear winner among them.** They are within 5% of each other, and the best one changes with the week.
- **The ranking depends on how you call them.** When the 12 series of a domain are forecast together, Chronos-3 base moves to first place over 7 days (1.038, against 1.046 for Timestral 209M and 1.075 for TimesFM).
- **Size buys little.** Timestral 28M is within 3% of the best score and more than four times faster than the next one.
- **The gain depends on the data.** It is large on Wikipedia. On electricity over 7 days, MSTL is only 7% behind the best model.

## Which one?

| Your situation | Use |
|---|---|
| Commercial use, no licence question | Chronos-3 (Apache 2.0) |
| Speed, small GPU | Timestral 28M |
| Many related series to forecast together | Chronos-3 base |
| Research or personal projects | Any of them, measured on your own series |
| Strong, regular daily and weekly patterns, no GPU | MSTL is a serious option |

## Contents

| Path | What it is |
|---|---|
| [`notebooks/time-series-benchmark.ipynb`](notebooks/time-series-benchmark.ipynb) | The benchmark, 9 sections, with charts, runs top-to-bottom |
| [`scripts/time_series_benchmark.py`](scripts/time_series_benchmark.py) | Same content as `demo_*()` functions, `main()` runs them in order |
| [`scripts/download_data.py`](scripts/download_data.py) | Downloads the data again, for other dates |
| [`data/hourly_series.csv.gz`](data/) | The 36 series, December 20, 2025 to December 27, 2026 (0.9 MB) |

## How to run

**Linux**

```bash
uv sync --group time-series
uv run python evaluation/time-series/scripts/time_series_benchmark.py
uv run jupyter lab                   # or the notebook
```

**Windows.** PyPI only ships a CPU build of torch for Windows, so replace it with a CUDA one. The [LoRA README](../../fine-tuning/lora/README.md#how-to-run) explains why the suffix and `--no-sync` matter.

```bash
uv sync --group time-series
uv pip install "torch==2.13.0+cu126" --index-url https://download.pytorch.org/whl/cu126
uv run --no-sync python evaluation/time-series/scripts/time_series_benchmark.py
uv run --no-sync jupyter lab
```

The first run downloads about 3.5 GB of weights. After that, a full run takes about 15 minutes on an RTX 2070 Super. If HuggingFace is slow to answer, set `HF_HUB_OFFLINE=1` once the weights are downloaded.

This group cannot be installed together with `ragas`, `lora`, `qlora` or `prompt-tuning`: `statsforecast` needs pandas 2, and they use pandas 3. `uv sync --group ...` switches from one to the other.

## Sections

1. **The Data** — 36 series, and why December 2026
2. **Simple Baselines** — seasonal naive, AutoETS, MSTL
3. **A First Forecast** — one series, then Christmas week with the three families
4. **Accuracy** — over 24 hours and 7 days, by domain
5. **Is the Difference Real?** — week by week, and series by series
6. **Uncertainty** — do the 80% intervals hold 80% of the values?
7. **Speed and Memory**
8. **How Much History?** — 8 weeks, 12 weeks, 11 months
9. **Forecasting Series Together** — the mode that changes the ranking

## Good to know

- **Chronos-3 can leak the future in a backtest.** By default, the series of a batch see each other (`cross_learning=True`). If a batch mixes several start dates, a forecast can read values it is supposed to predict. The benchmark switches this off, and uses joint forecasts only between series with the same start date.
- **Forecasts can be clipped at zero.** All three libraries do it by default when the history is positive. A city that has been above 0 °C all autumn could then never freeze, so it is switched off here.
- **The test is small.** One winter month with Christmas, hourly data, three domains, and series that are not independent. It does not give a universal ranking.
- **No calendar and no weather forecast.** The models only see past values, and in the example of section 3 (Brittany), all three families miss the drop in electricity demand on December 25. All three also accept extra inputs such as holidays or temperature forecasts, which are not tested here.
- **Recent values can be revised.** Electricity from November 2026 on is real-time data, and history comes from a second, consolidated RTE dataset. The data file is committed so that results do not move.
- **Speed is for batches of 36 in 32-bit.** The baselines use 8 CPU processes, and their time includes starting them. It moved by up to 4 times between two runs, while the GPU times moved by less than 10%.

## Why not Kumo or NVIDIA?

Kumo's models are now published by NVIDIA. [Kumo-Forecast](https://huggingface.co/nvidia/Kumo-Forecast) forecasts time series, but its model card only lists Linux, and it adds a trained forecasting head to an older model (MOMENT), so it is not the same kind of comparison. The other open models, Kumo-Tabular and Kumo-Relational, work on tables.

## Data sources

| Series | Source | Licence |
|---|---|---|
| Electricity | RTE, through [ODRE](https://odre.opendatasoft.com/) | Licence Ouverte 2.0 |
| Page views | [Wikimedia Analytics API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/) | CC0 1.0 |
| Temperature | [Open-Meteo](https://open-meteo.com/) archive | CC BY 4.0 |

Values were averaged to hourly steps for electricity, and the one hour missing when the clocks change was interpolated.
