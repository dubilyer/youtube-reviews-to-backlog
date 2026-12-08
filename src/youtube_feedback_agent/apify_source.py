import time
from collections import deque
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
    if max_videos is None:
        return run_actor({**search, **options}, token, limit)

    candidates = run_actor({**search, "listOnly": True}, token, limit)
    languages = set(config["languages"])
    by_query = {query: [] for query in config["search_queries"]}
    unattributed = []
    skipped = []
    for row in candidates:
        if row.get("status") == "error":
            skipped.append(row)
            continue
        video_id = row.get("videoId")
        if row.get("status") != "listed" or not isinstance(video_id, str) or not VIDEO_ID.fullmatch(video_id):
            raise ValueError("Apify caption discovery returned an invalid video row.")
        available = row.get("availableLanguages")
        if not isinstance(available, list) or any(not isinstance(language, str) for language in available):
            raise ValueError(f"Apify did not return a caption language list for {video_id}.")
        if not languages.intersection(available):
            code = "LANGUAGE_NOT_AVAILABLE" if available else "NO_CAPTIONS"
            skipped.append({**row, "status": "error", "error": {"code": code}})
            continue
        source = row.get("source")
        query = source.get("input") if isinstance(source, dict) else None
        by_query.get(query if isinstance(query, str) else None, unattributed).append(video_id)

    # Give each search a turn even when the Actor returns rows in a different order.
    queues = deque(iter(group) for group in (*by_query.values(), unattributed))
    seen = set()
    videos = []
    while queues and len(videos) < max_videos:
        queue = queues.popleft()
        video_id = next((candidate for candidate in queue if candidate not in seen), None)
        if video_id is not None:
            seen.add(video_id)
            videos.append(video_id)
            queues.append(queue)
    if videos:
        transcripts = run_actor({"videos": videos, **options, "strictLanguage": True}, token, len(videos))
        return transcripts + skipped
    return skipped


def run_data(response):
    run = response.get("data") if isinstance(response, dict) else None
    if not isinstance(run, dict) or not isinstance(run.get("status"), str):
        raise ValueError("Apify returned an invalid run response.")
    return run


def run_actor(body, token, limit):
    auth = f"Bearer {token}"
    response = request_json("POST", f"{API}/actors/{ACTOR}/runs", auth, body)
    run = run_data(response)
    if not isinstance(run.get("id"), str) or not run["id"]:
        raise ValueError("Apify did not return a run ID.")
    run_id = quote(run["id"], safe="")
    deadline = time.monotonic() + 300
    while run["status"] not in {"SUCCEEDED", "FAILED", "TIMED-OUT", "ABORTED"}:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Apify run {run_id} is still active. Inspect it in Apify Console.")
        time.sleep(3)
        run = run_data(request_json("GET", f"{API}/actor-runs/{run_id}", auth))
    if run["status"] != "SUCCEEDED":
        raise RuntimeError(f"Apify run {run_id} ended with status {run['status']}.")

    if not isinstance(run.get("defaultDatasetId"), str) or not run["defaultDatasetId"]:
        raise ValueError(f"Apify run {run_id} did not return a dataset ID.")
    dataset_id = quote(run["defaultDatasetId"], safe="")
    query = urlencode({"format": "json", "limit": limit})
    rows = request_json("GET", f"{API}/datasets/{dataset_id}/items?{query}", auth)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise RuntimeError(f"Apify dataset {dataset_id} did not contain a list of rows.")
    return rows
