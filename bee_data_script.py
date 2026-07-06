import os, json, time, requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

OUTPUT_DIR = "bee_images_from_multiple_states"
CHECKPOINT = "bee_checkpoint.json"
MAX_IMAGES = 100000  # ~3x the original ~4,743-image Rhode Island-only dataset
WORKERS = 8

PLACE_IDS = [8, 2, 49]  # Rhode Island, Massachusetts, Connecticut

session = requests.Session()
retry = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retry))


def download(url, path, label):
    tmp = path + ".tmp"
    for attempt in range(4):
        try:
            r = session.get(url, timeout=30)
            if r.ok:
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, path)
                return label
            break
        except requests.exceptions.ConnectionError:
            time.sleep(2 ** attempt)
    if os.path.exists(tmp):
        os.remove(tmp)
    return None


def collect_jobs(results):
    jobs = []
    for obs in results:
        taxon = obs.get("taxon", {})
        if not taxon:
            continue
        species = taxon["name"].replace(" ", "_")
        os.makedirs(f"{OUTPUT_DIR}/{species}", exist_ok=True)
        photos = obs.get("photos", [])
        if photos:
            url = photos[0].get("url", "").replace("square", "large")
            path = f"{OUTPUT_DIR}/{species}/{obs['id']}.jpg"
            if url and not os.path.exists(path):
                jobs.append((url, path, f"{species.replace('_', ' ')} — {obs['id']}"))
    return jobs


def fetch_page(id_below=None):
    params = {
        "taxon_id": 630955,
        "place_id": ",".join(str(p) for p in PLACE_IDS),
        "quality_grade": "research",
        "photos": True,
        "per_page": 200,
        "order": "desc",
        "order_by": "id",
    }
    if id_below:
        params["id_below"] = id_below

    for attempt in range(5):
        try:
            data = session.get("https://api.inaturalist.org/v1/observations",
                               params=params, timeout=30).json()
            if "results" in data:
                return data
            tqdm.write(f"Unexpected response: {data}, retrying...")
        except requests.exceptions.ConnectionError:
            tqdm.write(f"Connection error, retrying...")
        time.sleep(2 ** attempt)
    return {}


id_below = None
if os.path.exists(CHECKPOINT):
    with open(CHECKPOINT) as f:
        id_below = json.load(f).get("id_below")
    print(f"Resuming from id_below={id_below}...")

downloaded = 0
progress = tqdm(total=MAX_IMAGES, unit="img")

with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    while downloaded < MAX_IMAGES:
        data = fetch_page(id_below)
        results = data.get("results", [])

        if not results:
            tqdm.write("All available iNaturalist images downloaded.")
            if os.path.exists(CHECKPOINT):
                os.remove(CHECKPOINT)
            break

        id_below = min(obs["id"] for obs in results)

        jobs = collect_jobs(results)
        futures = {pool.submit(download, url, path, label): label for url, path, label in jobs}

        for fut in as_completed(futures):
            label = fut.result()
            if label:
                downloaded += 1
                progress.update(1)
                progress.set_postfix_str(label)
            if downloaded >= MAX_IMAGES:
                break

        with open(CHECKPOINT, "w") as f:
            json.dump({"id_below": id_below}, f)

        if len(results) < 200:
            tqdm.write("All available iNaturalist images downloaded.")
            os.remove(CHECKPOINT)
            break

progress.close()
print(f"Done. {downloaded} new images in {os.path.abspath(OUTPUT_DIR)}/")
