"""
Download the benchmark data: 36 hourly series from three free public sources.

    python download_data.py

The result is committed as data/hourly_series.csv.gz, so the benchmark does not need
this script. Run it with later dates to test on newer data.

Sources
    electricity  Demand of the 12 mainland French regions, in MW (RTE, via ODRE)
    wikipedia    Page views of 12 language editions, users only (Wikimedia)
    temperature  Air temperature at 2 m in 12 cities, in degrees C (Open-Meteo archive)
"""

import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

START = pd.Timestamp("2025-12-20")
END = pd.Timestamp("2026-12-28")  # not included
DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "hourly_series.csv.gz"

ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{}/exports/json"
WIKIMEDIA = "https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/{}.wikipedia/all-access/user/hourly/{}/{}"
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"

LANGUAGES = ["en", "fr", "de", "es", "it", "pt", "ja", "ru", "pl", "nl", "tr", "ar"]
CITIES = {
    "paris": (48.85, 2.35), "madrid": (40.42, -3.70), "stockholm": (59.33, 18.07), "cairo": (30.04, 31.24),
    "nairobi": (-1.29, 36.82), "delhi": (28.61, 77.21), "tokyo": (35.68, 139.69), "sydney": (-33.87, 151.21),
    "new-york": (40.71, -74.01), "denver": (39.74, -104.99), "mexico-city": (19.43, -99.13), "sao-paulo": (-23.55, -46.63),
}


def get_json(url, **params):
    """GET with a pause when the server says we are asking too fast."""
    for attempt in range(5):
        response = requests.get(url, params=params, headers={"User-Agent": "forecast-benchmark/1.0"}, timeout=300)
        if response.status_code != 429:
            break
        time.sleep(float(response.headers.get("Retry-After", 5 * (attempt + 1))))
    response.raise_for_status()
    return response.json()


def electricity():
    # (dataset, region column, demand column): history up to October, then the real-time feed
    sources = [
        ("consommation-quotidienne-brute-regionale", "region", "consommation_brute_electricite_rte"),
        ("eco2mix-regional-tr", "libelle_region", "consommation"),
    ]
    tables = []
    for dataset, region, demand in sources:
        rows = pd.DataFrame(get_json(
            ODRE.format(dataset),
            select=f"date_heure,{region} as region,{demand} as demand",
            where=f"date_heure >= '{START:%Y-%m-%d}' and date_heure < '{END:%Y-%m-%d}' and {demand} is not null",
        ))
        rows["date_heure"] = pd.to_datetime(rows["date_heure"], utc=True).dt.tz_localize(None)
        # Half-hourly or quarter-hourly power, averaged to hourly
        tables.append(rows.pivot_table(index="date_heure", columns="region", values="demand").resample("h").mean())
    table = tables[0].combine_first(tables[1]).round()
    return table.rename(columns=lambda name: f"electricity/{plain(name)}")


def plain(name):
    """'Île-de-France' -> 'ile-de-france'"""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return ascii_name.lower().replace(" ", "-").replace("'", "-")


def wikipedia(language):
    last = END - pd.offsets.Hour(1)
    items = get_json(WIKIMEDIA.format(language, f"{START:%Y%m%d%H}", f"{last:%Y%m%d%H}"))["items"]
    views = {pd.to_datetime(item["timestamp"], format="%Y%m%d%H"): item["views"] for item in items}
    return pd.Series(views, name=f"wikipedia/{language}")


def temperature(city):
    latitude, longitude = CITIES[city]
    hourly = get_json(
        OPEN_METEO, latitude=latitude, longitude=longitude, hourly="temperature_2m",
        start_date=f"{START:%Y-%m-%d}", end_date=f"{END - pd.offsets.Day(1):%Y-%m-%d}",
    )["hourly"]
    return pd.Series(hourly["temperature_2m"], index=pd.to_datetime(hourly["time"]), name=f"temperature/{city}")


def main():
    with ThreadPoolExecutor(3) as pool:
        demand = pool.submit(electricity)
        series = [*pool.map(wikipedia, LANGUAGES), *pool.map(temperature, CITIES)]
        table = pd.concat([demand.result(), *series], axis=1)
    table = table.reindex(pd.date_range(START, END, freq="h", inclusive="left", name="time"))

    missing = table.isna().sum()
    print(f"{table.shape[1]} series x {len(table)} hours, {missing.sum()} missing values")
    print(missing[missing > 0].to_string())
    table = table.interpolate(limit=3)  # only the hour lost when the clocks change
    assert not table.isna().any().any(), "a source has a long gap"
    DATA_FILE.parent.mkdir(exist_ok=True)
    table.to_csv(DATA_FILE)
    print(f"Saved {DATA_FILE} ({DATA_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
