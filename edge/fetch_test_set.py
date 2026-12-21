"""Download bee photos the classifier has never seen, for calibration and testing.

The classifier was trained on every research-grade bee photo iNaturalist had
for Rhode Island, Massachusetts and Connecticut in early July 2026 (the weights
were uploaded on July 6). Any observation *created* after that cannot have been
in the training set, so this pulls a seeded random sample of observations
created between CREATED_FROM and CREATED_TO, using the same query as
bee_data_script.py.

The sample is split in two, with no overlap:
    edge/data/calib/  - used to calibrate the int8 model
    edge/data/test/   - used to measure accuracy

Folders are named by taxon, the same way bee_data_script.py names them, so the
labelling rule from bee_classifier.ipynb (top-10 species, otherwise "other")
carries over.

Usage:
    python edge/fetch_test_set.py
"""

import csv
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

DATA_DIR = Path(__file__).parent / "data"
MANIFEST = DATA_DIR / "manifest.csv"

CREATED_FROM = "2026-07-15"
CREATED_TO = "2026-12-20"
N_CALIB = 500
N_TEST = 2000
SEED = 42
WORKERS = 8

TAXON_ID = 630955  # same taxon as bee_data_script.py
PLACE_IDS = [8, 2, 49]  # Rhode Island, Massachusetts, Connecticut

session = requests.Session()
session.headers["User-Agent"] = "buzzcam-edge-eval (github.com/Windshield-Viper)"
retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retry))


def list_observations():
    """Every matching observation in the date window, oldest first."""
    rows = []
    id_above = None
    progress = tqdm(desc="listing observations", unit="obs")
    while True:
        params = {
            "taxon_id": TAXON_ID,
            "place_id": ",".join(str(p) for p in PLACE_IDS),
            "quality_grade": "research",
            "photos": "true",
            "created_d1": CREATED_FROM,
            "created_d2": CREATED_TO,
            "per_page": 200,
            "order": "asc",
            "order_by": "id",
        }
        if id_above:
            params["id_above"] = id_above
        resp = session.get("https://api.inaturalist.org/v1/observations", params=params, timeout=30)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if not results:
            break
        for obs in results:
            taxon = obs.get("taxon") or {}
            photos = obs.get("photos") or []
            if not taxon or not photos or not photos[0].get("url"):
                continue
            rows.append(
                {
                    "obs_id": obs["id"],
                    "taxon": taxon["name"],
                    "created_at": obs.get("created_at", ""),
                    "license": photos[0].get("license_code") or "",
                    "url": photos[0]["url"].replace("square", "large"),
                }
            )
        progress.update(len(results))
        id_above = max(obs["id"] for obs in results)
        time.sleep(1)  # iNaturalist asks for about one request per second
    progress.close()
    return rows


def download(row):
    folder = DATA_DIR / row["split"] / row["taxon"].replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{row['obs_id']}.jpg"
    if path.exists():
        return True
    resp = session.get(row["url"], timeout=30)
    if not resp.ok:
        return False
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    return True


def main():
    rows = list_observations()
    print(f"{len(rows)} research-grade observations created {CREATED_FROM} to {CREATED_TO}")
    if len(rows) < N_CALIB + N_TEST:
        raise SystemExit("Not enough observations in the window for the requested sample.")

    random.seed(SEED)
    sample = random.sample(rows, N_CALIB + N_TEST)
    for i, row in enumerate(sample):
        row["split"] = "calib" if i < N_CALIB else "test"

    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(download, row) for row in sample]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="downloading", unit="img"):
            if not fut.result():
                failed += 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "obs_id", "taxon", "created_at", "license", "url"])
        writer.writeheader()
        writer.writerows(sample)

    print(f"Wrote {MANIFEST} ({N_CALIB} calib + {N_TEST} test, {failed} failed downloads)")


if __name__ == "__main__":
    main()
