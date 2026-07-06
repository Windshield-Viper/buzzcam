"""Pull hour-by-hour weather for every date that has camera-trap data.

Scans DATA_DIR for clip/image filenames (which embed a YYMMDDHHMMSS
timestamp), finds the covered date range, and fetches hourly weather for
that range from Open-Meteo's free historical archive API (no key needed)
at the property trailhead coordinates.
"""

import csv
import re
from pathlib import Path

import requests

DATA_DIR = Path("data")
OUTPUT_CSV = Path("weather_hourly.csv")

# Property trailhead: about 41.75°N, 71.33°W, rounded to ~1 km
LAT = 41.75
LON = -71.33

TIMESTAMP_RE = re.compile(r"NSCF----_(\d{2})(\d{2})(\d{2})\d{6}_")

HOURLY_VARS = [
    "temperature_2m",
    "precipitation",
    "windspeed_10m",
    "cloudcover",
    "relativehumidity_2m",
]


def find_dates() -> set[str]:
    dates = set()
    for path in DATA_DIR.rglob("*"):
        if path.suffix.lower() not in (".mp4", ".jpg", ".jpeg"):
            continue
        match = TIMESTAMP_RE.search(path.name)
        if match:
            yy, mm, dd = match.groups()
            dates.add(f"20{yy}-{mm}-{dd}")
    return dates


def fetch_weather(start_date: str, end_date: str) -> dict:
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": LAT,
            "longitude": LON,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(HOURLY_VARS),
            "timezone": "America/New_York",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["hourly"]


def main():
    dates = find_dates()
    if not dates:
        raise SystemExit(f"No dated clips/stills found under {DATA_DIR}/")

    start_date, end_date = min(dates), max(dates)
    print(f"Camera data covers {len(dates)} distinct date(s) from {start_date} to {end_date}")

    hourly = fetch_weather(start_date, end_date)

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "hour"] + HOURLY_VARS)
        for i, timestamp in enumerate(hourly["time"]):
            date, hour = timestamp.split("T")
            if date not in dates:
                continue  # keep only dates that actually have camera data
            writer.writerow([date, hour] + [hourly[var][i] for var in HOURLY_VARS])

    print(f"Wrote hourly weather for {len(dates)} day(s) to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
