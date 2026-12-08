import base64
import re
from urllib.parse import urlsplit

from .http import request_json
from .workflow import evidence_url, validate_plan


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

    def create(self, product, finding):
        kind = {"complaint": "Complaint", "feature_request": "Feature request"}[finding["kind"]]
        content = [paragraph(f"Product: {product}"), paragraph(f"Feedback: {kind}"),
                   paragraph(f"Scenario: {finding['scenario']}"),
                   paragraph(f"Observation: {finding['observation']}"),
                   paragraph("Triage: Can we confirm this behavior or need in the current release?"),
                   paragraph("Evidence:")]
        for source in finding["evidence"]:
            seconds = int(source["start_seconds"])
            content.append(paragraph(f"{source['video_title']} ({seconds // 60}:{seconds % 60:02d})",
                                     evidence_url(source)))
        result = request_json("POST", f"{self.base}/issue", self.auth, {"fields": {
            "project": {"key": self.project}, "issuetype": {"id": self.issue_type_id},
            "summary": finding["title"], "labels": ["youtube-feedback"],
            "description": {"type": "doc", "version": 1, "content": content},
        }})
        key = result.get("key")
        if not isinstance(key, str) or not key:
            raise RuntimeError(f"Jira did not return an issue key for {finding['title']}.")
        return key


def apply_plan(plan, jira):
    validate_plan(plan)
    for finding in plan["findings"]:
        yield jira.create(plan["product"], finding)
