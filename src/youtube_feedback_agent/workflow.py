import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}\Z")
KIND_LABELS = {"bug": "Reported bug", "complaint": "Complaint", "feature_request": "Feature request"}
FINDING_SCOPES = {"product": "First-party product", "plugin": "Plugin", "integration": "Integration"}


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
    anchors = evidence_anchors(item)
    identity = [product.casefold(), item["kind"], item["title"].casefold(), anchors]
    if item.get("scope") in ("plugin", "integration"):
        identity.extend([item["scope"], item["component"].casefold()])
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:24]


def evidence_anchors(finding):
    return tuple(sorted((source["video_id"], source["segment_id"]) for source in finding["evidence"]))


def deduplicate_findings(findings, audit):
    # A finding is one claim at one caption location; the review decides its kind.
    unique = {}
    for item in findings:
        canonical = unique.setdefault(evidence_anchors(item), item)
        if canonical is not item:
            audit[item["_candidate_id"]]["duplicate_of"] = canonical["_candidate_id"]
    return list(unique.values())


def evidence_url(source):
    return f"https://www.youtube.com/watch?v={source['video_id']}&t={int(source['start_seconds'])}s"


def mention_count(finding):
    return len({source["video_id"] for source in finding["evidence"]})


def finding_owner(finding):
    scope = finding.get("scope")
    if scope is None:
        return None
    label = FINDING_SCOPES[scope]
    component = finding["component"]
    return f"{label} ({component})" if component else label


def normalize_scope(item, component_aliases=None):
    scope = item.get("scope", "product")
    if not isinstance(scope, str) or scope not in FINDING_SCOPES:
        raise ValueError("A finding must identify the product, plugin, or integration it concerns.")
    component = item.get("component", "")
    if scope == "product":
        return scope, ""
    component = clean_text(component, "component", 150)
    return scope, (component_aliases or {}).get(component.casefold(), component)


def one_source_per_video(evidence):
    sources = {}
    for source in sorted(evidence, key=lambda item: (item["video_id"], item["start_seconds"], item["segment_id"])):
        sources.setdefault(source["video_id"], source)
    return list(sources.values())


def normalize_finding(item, video_id, title, segments, component_aliases):
    if not isinstance(item, dict):
        raise ValueError("Finding must be an object.")
    kind = item.get("kind")
    if not isinstance(kind, str) or kind not in KIND_LABELS:
        raise ValueError("Missing or unsupported finding kind.")
    # Recorded demo responses use the legacy list of segment IDs.
    ids = [item["evidence_id"]] if "evidence_id" in item else item.get("evidence_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError("Missing transcript evidence.")
    if any(type(index) is not int or index not in segments for index in ids):
        raise ValueError("Finding refers to an unknown transcript segment.")
    evidence = []
    for index in sorted(set(ids)):
        start = segments[index]["start"]
        before = " ".join(segment["text"] for segment in segments.values()
                          if start - 25 <= segment["start"] < start)[-449:]
        after = " ".join(segment["text"] for segment in segments.values()
                         if start <= segment["start"] <= start + 25)[:750]
        prefix = before + " " if before else ""
        source = {"video_id": video_id, "video_title": title, "segment_id": index,
                  "start_seconds": start, "excerpt": prefix + after, "excerpt_offset": len(prefix)}
        evidence.append({**source, "url": evidence_url(source)})
    scope, component = normalize_scope(item, component_aliases)
    return {
        "kind": kind,
        "scope": scope,
        "component": component,
        "title": clean_text(item.get("title"), "title", 160),
        "scenario": clean_text(item.get("scenario"), "scenario", 600),
        "observation": clean_text(item.get("observation"), "observation", 900),
        "evidence": evidence,
    }


def finding_key(finding):
    return finding["kind"], finding["scope"], finding["component"].casefold()


def resolve_groups(proposals, findings):
    """Return (indices, issue title) pairs; every finding not in a valid group stays alone.

    A valid group has one issue title and members of the same kind and owner. A finding
    claimed by two groups is ambiguous, so it stays alone and the rest of each group remains.
    """
    occurrences = Counter()
    candidates = []
    ignored = 0
    for proposal in proposals:
        ids = proposal.get("ids") if isinstance(proposal, dict) else None
        issue = proposal.get("issue") if isinstance(proposal, dict) else None
        if not isinstance(ids, list) or len(set(ids)) < 2:
            continue  # Nothing to merge.
        indices = sorted({index for index in ids if type(index) is int and 0 <= index < len(findings)})
        if (len(indices) != len(set(ids)) or not isinstance(issue, str) or not issue.strip()
                or len({finding_key(findings[index]) for index in indices}) != 1):
            ignored += 1
            continue
        occurrences.update(indices)
        candidates.append((indices, clean_text(issue, "group issue", 160)))

    accepted = []
    for indices, issue in candidates:
        members = [index for index in indices if occurrences[index] == 1]
        if len(members) >= 2:
            accepted.append((members, issue))
        else:
            ignored += 1
    assigned = {index for group, _ in accepted for index in group}
    singletons = [([index], None) for index in range(len(findings)) if index not in assigned]
    return accepted + singletons, ignored


def merge_findings(product, findings, groups, audit):
    merged = {}
    for group, issue in groups:
        members = [findings[index] for index in sorted(group)]
        evidence = one_source_per_video(source for item in members for source in item["evidence"])
        item = {**members[0], "evidence": evidence, "mentions": len(evidence)}
        if issue:
            item["title"] = issue
        del item["_candidate_id"]
        item["id"] = finding_id(product, item)
        merged[item["id"]] = item
        for member in members:
            audit[member["_candidate_id"]]["finding_id"] = item["id"]
    return sorted(merged.values(), key=lambda finding: finding["mentions"], reverse=True)


def build_plan(product, rows, extractor, source, *, component_aliases=None):
    component_aliases = component_aliases or {}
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
        entries = []
        for batch in batches:
            segments = {item["id"]: item for item in batch}
            for item in extractor.extract(product, video_id, title, batch):
                entry = {"video_id": video_id}
                try:
                    entry["extracted"] = normalize_finding(item, video_id, title, segments, component_aliases)
                except ValueError as error:
                    entry["input"] = item
                    entry["normalization_error"] = str(error)
                entries.append(entry)
        return entries

    # Keep input order for the finding IDs sent to the grouping pass.
    with ThreadPoolExecutor(max_workers=3) as pool:
        audit = [entry for entries in pool.map(analyze_transcript, videos) for entry in entries]
    findings, warnings = [], []
    for index, entry in enumerate(audit):
        entry["id"] = index
        if "extracted" in entry:
            findings.append({**entry["extracted"], "_candidate_id": index})
        else:
            warnings.append(f"Skipped invalid candidate from {entry['video_id']}: {entry['normalization_error']}")

    candidates = deduplicate_findings(findings, audit)
    decisions = extractor.review(product, candidates) if candidates else []
    if len(decisions) != len(candidates):
        raise ValueError("Review must return one verdict per candidate.")
    reviewed = []
    for finding, decision in zip(candidates, decisions):
        candidate_id = finding["_candidate_id"]
        if (not isinstance(decision, dict) or decision.get("verdict") not in ("keep", "reject")
                or decision.get("kind") not in tuple(KIND_LABELS)):
            raise ValueError(f"Invalid review verdict for candidate {candidate_id}.")
        scope, component = normalize_scope(decision, component_aliases)
        audit[candidate_id]["review"] = {
            "verdict": decision["verdict"], "kind": decision["kind"],
            "scope": scope, "component": component,
            "reason": clean_text(decision.get("reason"), f"review reason for candidate {candidate_id}", 600),
        }
        if decision["verdict"] == "keep":
            reviewed.append({**finding, "kind": decision["kind"], "scope": scope, "component": component})

    excluded = len(candidates) - len(reviewed)
    accepted = deduplicate_findings(reviewed, audit)
    proposals = extractor.group(product, accepted) if len(accepted) > 1 else []
    groups, ignored_groups = resolve_groups(proposals, accepted)
    plan = {"schema_version": 1, "product": product, "source": source,
            "videos_analyzed": len(seen), "skipped": skipped,
            "findings": merge_findings(product, accepted, groups, audit), "candidate_audit": audit}
    if excluded:
        plan["excluded_by_review"] = excluded
    if ignored_groups:
        warnings.append(
            f"Ignored {ignored_groups} invalid or conflicting grouping proposal(s). "
            "Affected findings were kept separate."
        )
    if warnings:
        plan["warnings"] = warnings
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
        if "scope" in item or "component" in item:
            if normalize_scope(item) != (item.get("scope"), item.get("component")):
                raise ValueError("The saved finding's scope and component are inconsistent.")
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
