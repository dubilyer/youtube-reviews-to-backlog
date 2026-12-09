import base64
import re
import sqlite3
from contextlib import closing
from urllib.parse import urlencode, urlsplit

from .http import ApiError, request_json
from .workflow import KIND_LABELS, evidence_url, finding_owner, mention_count, validate_plan


def paragraph(text, url=None):
    node = {"type": "text", "text": text}
    if url:
        node["marks"] = [{"type": "link", "attrs": {"href": url}}]
    return {"type": "paragraph", "content": [node]}


class JiraClient:
    def __init__(self, base_url, project, issue_type_id, email, token):
        url = urlsplit(base_url)
        if (url.scheme != "https" or not re.fullmatch(r"[\w-]+\.atlassian\.net", url.netloc)
                or url.path not in {"", "/"} or url.query or url.fragment):
            raise ValueError("JIRA_BASE_URL must be a Jira Cloud HTTPS site URL.")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,49}", project) or not re.fullmatch(r"[0-9]+", issue_type_id):
            raise ValueError("Set a valid Jira project key and numeric issue type ID.")
        self.base = f"https://{url.netloc.lower()}/rest/api/3"
        self.project = project
        self.issue_type_id = issue_type_id
        credentials = base64.b64encode(f"{email}:{token}".encode("utf-8")).decode("ascii")
        self.auth = f"Basic {credentials}"

    def find_published(self, finding_id):
        query = urlencode({
            "jql": f'project = "{self.project}" AND labels = "yf-{finding_id}"',
            "fields": "key",
            "maxResults": 2,
        })
        result = request_json("GET", f"{self.base}/search/jql?{query}", self.auth)
        issues = result.get("issues") if isinstance(result, dict) else None
        if not isinstance(issues, list):
            raise ValueError("Jira did not return an issue list for the publication lookup.")
        if len(issues) > 1:
            raise ValueError(f"Multiple Jira issues have the label yf-{finding_id}. Resolve the duplicate first.")
        if result.get("nextPageToken"):
            raise ValueError("Jira publication lookup returned an incomplete result.")
        if not issues:
            return None
        key = issues[0].get("key") if isinstance(issues[0], dict) else None
        if not isinstance(key, str) or not key:
            raise ValueError("Jira publication lookup returned an issue without a key.")
        return key

    def create(self, product, finding, *, videos_analyzed):
        kind = KIND_LABELS[finding["kind"]]
        content = [paragraph(f"Product: {product}"), paragraph(f"Feedback: {kind}")]
        owner = finding_owner(finding)
        if owner:
            content.append(paragraph(f"Component: {owner}"))
        content.extend([paragraph(f"Scenario: {finding['scenario']}"),
                   paragraph(f"Observation: {finding['observation']}"),
                   paragraph(f"Mentioned in {mention_count(finding)} of {videos_analyzed} analyzed reviews."),
                   paragraph("Triage: Can we confirm this behavior or need in the current release?"),
                   paragraph("Evidence:")])
        for source in finding["evidence"]:
            seconds = int(source["start_seconds"])
            content.append(paragraph(f"{source['video_title']} ({seconds // 60}:{seconds % 60:02d})",
                                     evidence_url(source)))
        result = request_json("POST", f"{self.base}/issue", self.auth, {"fields": {
            "project": {"key": self.project}, "issuetype": {"id": self.issue_type_id},
            "summary": finding["title"], "labels": ["youtube-feedback", f"yf-{finding['id']}"],
            "description": {"type": "doc", "version": 1, "content": content},
        }})
        key = result.get("key") if isinstance(result, dict) else None
        if not isinstance(key, str) or not key:
            raise RuntimeError(f"Jira did not return an issue key for {finding['title']}.")
        return key


def apply_plan(plan, jira, *, state_path, retry_unconfirmed=None):
    validate_plan(plan)
    if retry_unconfirmed is not None and not any(
        finding["id"] == retry_unconfirmed for finding in plan["findings"]
    ):
        raise ValueError("--retry-unconfirmed must name a finding ID in the saved plan.")
    with closing(sqlite3.connect(state_path)) as state:
        state.execute("""
            CREATE TABLE IF NOT EXISTS publications (
                site TEXT NOT NULL,
                project TEXT NOT NULL,
                finding_id TEXT NOT NULL,
                issue_key TEXT,
                PRIMARY KEY (site, project, finding_id)
            )
        """)
        for finding in plan["findings"]:
            identity = (jira.base, jira.project, finding["id"])
            saved = state.execute(
                "SELECT issue_key FROM publications WHERE site = ? AND project = ? AND finding_id = ?",
                identity,
            ).fetchone()
            key = saved[0] if saved else None
            if key is None:
                key = jira.find_published(finding["id"])
            if key is None:
                # Reserve before writing so a timeout or concurrent run cannot create a duplicate.
                with state:
                    if finding["id"] == retry_unconfirmed:
                        state.execute(
                            """DELETE FROM publications
                               WHERE site = ? AND project = ? AND finding_id = ? AND issue_key IS NULL""",
                            identity,
                        )
                    reserved = state.execute(
                        "INSERT OR IGNORE INTO publications VALUES (?, ?, ?, NULL)", identity,
                    ).rowcount
                if not reserved:
                    raise RuntimeError(f"Publication of yf-{finding['id']} is unconfirmed. Check Jira for that label.")
                try:
                    key = jira.create(plan["product"], finding, videos_analyzed=plan["videos_analyzed"])
                except ApiError as error:
                    if error.status in {400, 401, 403, 404, 422, 429}:
                        with state:
                            state.execute(
                                "DELETE FROM publications WHERE site = ? AND project = ? AND finding_id = ?",
                                identity,
                            )
                    raise
            with state:
                state.execute(
                    """INSERT INTO publications VALUES (?, ?, ?, ?)
                       ON CONFLICT(site, project, finding_id) DO UPDATE SET issue_key = excluded.issue_key""",
                    (*identity, key),
                )
            yield key
