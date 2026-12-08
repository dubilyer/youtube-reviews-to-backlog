import time
from urllib.parse import quote, urlencode

from .http import request_json
from .workflow import VIDEO_ID


API = "https://api.apify.com/v2"
ACTOR = "dubilyer~bulk-youtube-transcripts"


def fetch_reviews(config, token, max_videos=None):
    if max_videos is not None and (type(max_videos) is not int or max_videos < 1):
        raise ValueError("The total video limit must be a positive integer.")
    search = {
        "searchQueries": config["search_queries"],
        "maxVideosPerSource": config["max_videos_per_query"],
    }
    options = {
        "languages": config["languages"],
        "outputFormats": ["segments"],
        "includeMetadata": True,
    }
    search_count = len(search["searchQueries"])
    limit = search_count * search["maxVideosPerSource"]
    if max_videos is None or max_videos >= limit:
        return run_actor({**search, **options}, token, limit)
    if search_count == 1:
        return run_actor({**search, **options, "maxVideosPerSource": max_videos}, token, max_videos)

    # The Actor's search limit applies to each query. Discover candidates before
    # ordering transcripts when one shared budget covers several queries.
    candidates = run_actor({**search, "listOnly": True}, token, limit)
    videos = list(dict.fromkeys(
        row["videoId"] for row in candidates if row.get("status") == "listed"
        and isinstance(row.get("videoId"), str) and VIDEO_ID.fullmatch(row["videoId"])
    ))[:max_videos]
    if not videos:
        return [row for row in candidates if row.get("status") == "error"]
    return run_actor({"videos": videos, **options}, token, len(videos))


def run_actor(body, token, limit):
    auth = f"Bearer {token}"
    response = request_json("POST", f"{API}/actors/{ACTOR}/runs", auth, body)
    run = response["data"]
    run_id = quote(run["id"], safe="")
    deadline = time.monotonic() + 300
    while run["status"] not in {"SUCCEEDED", "FAILED", "TIMED-OUT", "ABORTED"}:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Apify run {run_id} is still active. Inspect it in Apify Console.")
        time.sleep(3)
        run = request_json("GET", f"{API}/actor-runs/{run_id}", auth)["data"]
    if run["status"] != "SUCCEEDED":
        raise RuntimeError(f"Apify run {run_id} ended with status {run['status']}.")

    dataset_id = quote(run["defaultDatasetId"], safe="")
    query = urlencode({"format": "json", "limit": limit})
    rows = request_json("GET", f"{API}/datasets/{dataset_id}/items?{query}", auth)
    if not isinstance(rows, list):
        raise RuntimeError(f"Apify dataset {dataset_id} did not contain a list of rows.")
    return rows
