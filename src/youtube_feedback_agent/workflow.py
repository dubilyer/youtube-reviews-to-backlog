import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}\Z")
KIND_LABELS = {"bug": "Reported bug", "complaint": "Complaint", "feature_request": "Feature request"}


def segment_batches(segments):
    batch = []
    size = 0
    for index, item in enumerate(segments):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"Invalid text in transcript segment {index}.")
        text = item["text"].strip()
        if not text:
            continue
        start = item.get("start")
        if type(start) not in {float, int} or not math.isfinite(start) or start < 0:
            raise ValueError(f"Invalid start time in transcript segment {index}.")
        if batch and size + len(text) > 24000:
            yield batch
            batch = []
            size = 0
        batch.append({"id": index, "start": start, "text": text})
        size += len(text)
    if batch:
        yield batch


def clean_text(value, field, limit):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {field}.")
    return " ".join(value.split())[:limit].rstrip()


def finding_id(product, item):
    anchors = sorted((source["video_id"], source["segment_id"]) for source in item["evidence"])
    identity = [product.casefold(), item["kind"], item["title"].casefold(), anchors]
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:24]


def evidence_url(source):
    return f"https://www.youtube.com/watch?v={source['video_id']}&t={int(source['start_seconds'])}s"


def mention_count(finding):
    return len({source["video_id"] for source in finding["evidence"]})


def one_source_per_video(evidence):
    sources = {}
    for source in sorted(evidence, key=lambda item: (item["video_id"], item["start_seconds"], item["segment_id"])):
        sources.setdefault(source["video_id"], source)
    return list(sources.values())


def normalize_finding(item, video_id, title, segments):
    if not isinstance(item, dict):
        raise ValueError(f"Finding in {video_id} must be an object.")
    ids = item.get("evidence_ids")
    kind = item.get("kind")
    if not isinstance(kind, str) or kind not in KIND_LABELS or not isinstance(ids, list) or not ids:
        raise ValueError(f"Finding in {video_id} is missing a supported kind or evidence.")
    if any(type(index) is not int or index not in segments for index in ids):
        raise ValueError(f"Finding in {video_id} refers to an unknown transcript segment.")
    evidence = []
    for index in sorted(set(ids)):
        source = {"video_id": video_id, "video_title": title, "segment_id": index,
                  "start_seconds": segments[index]["start"]}
        evidence.append({**source, "url": evidence_url(source)})
    return {
        "kind": kind,
        "title": clean_text(item.get("title"), "title", 160),
        "scenario": clean_text(item.get("scenario"), "scenario", 600),
        "observation": clean_text(item.get("observation"), "observation", 900),
        "evidence": evidence,
    }


def resolve_groups(proposals, finding_count):
    candidates = []
    occurrences = Counter()
    for group in proposals:
        if not isinstance(group, list) or not group:
            continue
        indices = [index for index in group if type(index) is int and 0 <= index < finding_count]
        occurrences.update(indices)
        if len(indices) == len(group):
            candidates.append(indices)

    # Reject every proposal that claims a repeated index, even if another proposal is malformed.
    accepted = [group for group in candidates if all(occurrences[index] == 1 for index in group)]
    assigned = {index for group in accepted for index in group}
    singletons = [[index] for index in range(finding_count) if index not in assigned]
    return accepted + singletons, len(proposals) - len(accepted)


def merge_findings(product, findings, groups):
    merged = {}
    for group in groups:
        by_kind = {}
        for index in sorted(group):
            finding = findings[index]
            by_kind.setdefault(finding["kind"], []).append(finding)
        for members in by_kind.values():
            evidence = one_source_per_video(source for item in members for source in item["evidence"])
            item = {**members[0], "evidence": evidence, "mentions": len(evidence)}
            item["id"] = finding_id(product, item)
            merged[item["id"]] = item
    return sorted(merged.values(), key=lambda finding: finding["mentions"], reverse=True)


def build_plan(product, rows, extractor, source):
    videos = []
    skipped = []
    seen = set()
    for row in rows:
        video_id = row.get("videoId")
        segments = row.get("segments")
        if row.get("status") != "ok" or segments is None or segments == []:
            error = row.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            skipped.append({"input": video_id or row.get("input"), "reason": code or "NO_SEGMENTS"})
            continue
        if not isinstance(video_id, str) or not VIDEO_ID.fullmatch(video_id):
            raise ValueError("A successful transcript row is missing a valid video ID.")
        if video_id in seen:
            continue
        if not isinstance(segments, list):
            raise ValueError(f"Transcript segments for {video_id} must be an array.")
        title = clean_text(row.get("title") or video_id, "video title", 250)
        batches = list(segment_batches(segments))
        if not batches:
            skipped.append({"input": video_id, "reason": "NO_SEGMENTS"})
            continue
        seen.add(video_id)
        videos.append((video_id, title, batches))

    def analyze_transcript(video):
        video_id, title, batches = video
        findings = []
        for batch in batches:
            segments = {item["id"]: item for item in batch}
            for item in extractor.extract(product, video_id, title, batch):
                findings.append(normalize_finding(item, video_id, title, segments))
        return findings

    # Keep input order for the finding IDs sent to the grouping pass.
    with ThreadPoolExecutor(max_workers=3) as pool:
        findings = [item for result in pool.map(analyze_transcript, videos) for item in result]
    proposals = extractor.group(findings) if len(findings) > 1 else []
    groups, ignored_groups = resolve_groups(proposals, len(findings))
    plan = {"schema_version": 1, "product": product, "source": source,
            "videos_analyzed": len(seen), "skipped": skipped,
            "findings": merge_findings(product, findings, groups)}
    if ignored_groups:
        plan["warnings"] = [
            f"Ignored {ignored_groups} invalid or conflicting grouping proposal(s). "
            "Affected findings were kept separate."
        ]
    return plan


def validate_plan(plan):
    if not isinstance(plan, dict):
        raise ValueError("The saved plan must be a JSON object.")
    if plan.get("schema_version") != 1 or plan.get("source") not in ("apify", "transcripts"):
        raise ValueError("Jira publication requires a v1 plan produced from real transcript input.")
    product = clean_text(plan.get("product"), "product", 150)
    findings = plan.get("findings")
    if not isinstance(findings, list):
        raise ValueError("The saved plan must contain a findings array.")
    videos_analyzed = plan.get("videos_analyzed")
    if type(videos_analyzed) is not int or videos_analyzed < 0:
        raise ValueError("The saved plan must contain a nonnegative videos_analyzed count.")
    seen = set()
    for item in findings:
        if not isinstance(item, dict):
            raise ValueError("Each finding in the saved plan must be an object.")
        kind, evidence = item.get("kind"), item.get("evidence")
        if not isinstance(kind, str) or kind not in KIND_LABELS or not isinstance(evidence, list) or not evidence:
            raise ValueError("Every issue needs a supported kind and source evidence.")
        for field, limit in (("title", 160), ("scenario", 600), ("observation", 900)):
            if clean_text(item.get(field), field, limit) != item[field]:
                raise ValueError(f"Invalid {field} in saved plan.")
        for source in evidence:
            if not isinstance(source, dict):
                raise ValueError("Each evidence entry must be an object.")
            video_id = source.get("video_id")
            if not isinstance(video_id, str) or not VIDEO_ID.fullmatch(video_id):
                raise ValueError("Invalid evidence video ID.")
            clean_text(source.get("video_title"), "video title", 250)
            seconds, segment_id = source.get("start_seconds"), source.get("segment_id")
            if (type(seconds) not in {int, float} or not math.isfinite(seconds) or seconds < 0
                    or type(segment_id) is not int or segment_id < 0):
                raise ValueError("Invalid evidence location.")
            if source.get("url") != evidence_url(source):
                raise ValueError("Evidence link does not match the source location.")
        mentions = mention_count(item)
        saved_mentions = item.get("mentions", mentions)
        if type(saved_mentions) is not int or saved_mentions != mentions or mentions > videos_analyzed:
            raise ValueError("The saved plan has a mention count inconsistent with its evidence.")
        if item.get("id") != finding_id(product, item) or item["id"] in seen:
            raise ValueError("Finding ID does not match the saved plan or is duplicated.")
        seen.add(item["id"])
