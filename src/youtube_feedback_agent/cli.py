import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from .apify_source import fetch_reviews
from .extract import OpenAIExtractor
from .jira import JiraClient, apply_plan
from .jira_mcp import JIRA_MCP_TOOLS, build_jira_mcp_prompt
from .workflow import build_plan, clean_text, finding_owner, mention_count, validate_plan


class DemoExtractor:
    def __init__(self, fixture):
        self.fixture = fixture

    def extract(self, product, video_id, title, segments):
        findings = self.fixture["extractions"].get(video_id)
        if not isinstance(findings, list):
            raise ValueError(f"The demo fixture must provide a findings array for {video_id}.")
        return findings

    def group(self, product, findings):
        return self.fixture["groups"]

    def review(self, product, findings):
        decisions = self.fixture.get("verdicts", {})
        return [{
            "verdict": "keep", "kind": finding["kind"], "scope": finding["scope"],
            "component": finding["component"], "reason": "Recorded demo verdict.",
            **decisions.get(str(index), {}),
        } for index, finding in enumerate(findings)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(output.name)
    try:
        with output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} before running this command.")
    return value


def load_config(path):
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("Product configuration must be a JSON object.")
    config["product"] = clean_text(config.get("product"), "product", 150)
    config["languages"] = config.get("languages", ["en"])
    config["max_videos_per_query"] = config.get("max_videos_per_query", 8)
    for key in ("search_queries", "languages"):
        values = config.get(key)
        if not isinstance(values, list) or not values or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError(f"{key} must be a nonempty list of strings.")
        config[key] = [value.strip() for value in values]
    limit = config["max_videos_per_query"]
    if type(limit) is not int or limit < 1 or limit * len(config["search_queries"]) > 50:
        raise ValueError("The maximum across all search queries must be between 1 and 50 videos.")
    aliases = config.get("component_aliases", {})
    if not isinstance(aliases, dict):
        raise ValueError("component_aliases must map names to canonical component names.")
    config["component_aliases"] = {
        clean_text(alias, "component alias", 150).casefold(): clean_text(name, "component name", 150)
        for alias, name in aliases.items()
    }
    return config


def plan_command(args):
    config = load_config(args.config)
    if args.max_videos is not None:
        if args.max_videos < 1:
            raise ValueError("--max-videos must be a positive integer.")
        if args.demo or args.transcripts:
            raise ValueError("--max-videos applies to live Apify searches only.")
    if args.demo:
        fixture = read_json(args.demo)
        if (not isinstance(fixture, dict) or not isinstance(fixture.get("rows"), list)
                or not isinstance(fixture.get("extractions"), dict) or not isinstance(fixture.get("groups"), list)):
            raise ValueError("The demo fixture must contain rows, extractions, and groups.")
        rows, extractor, source = fixture["rows"], DemoExtractor(fixture), "demo"
    else:
        extractor = OpenAIExtractor(env("OPENAI_API_KEY"), os.environ.get("OPENAI_MODEL") or "gpt-4.1",
                                    os.environ.get("OPENAI_REVIEW_MODEL") or "gpt-4.1")
        if args.transcripts:
            rows, source = read_json(args.transcripts), "transcripts"
        else:
            rows, source = fetch_reviews(config, env("APIFY_TOKEN"), args.max_videos), "apify"
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Transcript input must be a JSON array of dataset rows.")

    # Keep the source data before calling the model so a failed plan can be rebuilt.
    if source == "apify":
        transcripts = args.out.with_name(f"{args.out.stem}.transcripts.json")
        write_json(transcripts, rows)
        print(f"Saved Apify transcripts to {transcripts}.", flush=True)
    print(f"Analyzing {len(rows)} transcript row(s).", flush=True)
    plan = build_plan(config["product"], rows, extractor, source, component_aliases=config["component_aliases"])
    write_json(args.out, plan)
    for warning in plan.get("warnings", []):
        print(f"Warning: {warning}", file=sys.stderr)
    if plan.get("excluded_by_review"):
        print(f"Evidence review excluded {plan['excluded_by_review']} finding(s). "
              "See candidate_audit in the saved plan for the decisions and reasons.")
    print(f"Analyzed {plan['videos_analyzed']} video(s) and skipped {len(plan['skipped'])}. "
          f"Saved {len(plan['findings'])} finding(s) to {args.out}.")


def read_publishable_plan(path):
    plan = read_json(path)
    validate_plan(plan)
    return plan


def apply_command(args):
    plan = read_publishable_plan(args.plan)
    if not plan["findings"]:
        print("The plan contains no findings.")
        return
    jira = JiraClient(env("JIRA_BASE_URL"), env("JIRA_PROJECT_KEY"), env("JIRA_ISSUE_TYPE_ID"),
                      env("JIRA_EMAIL"), env("JIRA_API_TOKEN"))
    state_path = args.plan.resolve().parent / ".jira-publications.sqlite3"
    for key in apply_plan(plan, jira, state_path=state_path, retry_unconfirmed=args.retry_unconfirmed):
        print(f"jira: {key}", flush=True)


def jira_mcp_command(args):
    plan = read_publishable_plan(args.plan)
    findings = plan["findings"]
    if not findings:
        print("The plan contains no findings.")
        return
    if args.list:
        for number, finding in enumerate(findings, start=1):
            owner = finding_owner(finding)
            area = f" [{owner}]" if owner else ""
            print(f"{number}. [{finding['kind']}]{area} {finding['title']} "
                  f"({mention_count(finding)}/{plan['videos_analyzed']} reviews)")
        return

    number = args.finding
    if number is None:
        if len(findings) != 1:
            raise ValueError("Choose one finding with --finding. Use --list to see the choices.")
        number = 1
    if not 1 <= number <= len(findings):
        raise ValueError(f"--finding must be between 1 and {len(findings)}.")
    if not args.project or not args.project.strip() or not args.issue_type or not args.issue_type.strip():
        raise ValueError("Specify --project and --issue-type for the Jira draft.")

    prompt = build_jira_mcp_prompt(
        plan["product"], findings[number - 1], args.project.strip(), args.issue_type.strip(), args.site,
        videos_analyzed=plan["videos_analyzed"],
    )
    if not args.codex:
        print(prompt)
        return

    codex = shutil.which("codex")
    if codex is None:
        raise RuntimeError("The Codex CLI was not found. Install it or omit --codex to print the handoff.")
    return subprocess.run([
        codex,
        "-c", f"mcp_servers.atlassian.enabled_tools={json.dumps(JIRA_MCP_TOOLS)}",
        "-c", 'mcp_servers.atlassian.tools.createJiraIssue.approval_mode="prompt"',
        prompt,
    ], check=False).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(prog="youtube-feedback")
    commands = parser.add_subparsers(required=True)
    plan = commands.add_parser("plan", help="Analyze reviews and save a Jira issue plan.")
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--out", type=Path, default=Path("out/plan.json"))
    plan.add_argument("--max-videos", type=int, help="Cap transcript requests across all Apify queries.")
    sources = plan.add_mutually_exclusive_group()
    sources.add_argument("--transcripts", type=Path, help="Reuse an Apify JSON dataset export.")
    sources.add_argument("--demo", type=Path, help="Use synthetic transcripts and recorded model output.")
    plan.set_defaults(handler=plan_command)

    apply = commands.add_parser("apply", help="Create Jira issues from a saved plan.")
    apply.add_argument("--plan", type=Path, default=Path("out/plan.json"))
    apply.add_argument("--retry-unconfirmed", metavar="FINDING_ID",
                       help="Retry one uncertain create after checking Jira and stopping any other apply runs.")
    apply.set_defaults(handler=apply_command)

    jira_mcp = commands.add_parser("jira-mcp", help="Prepare one Jira issue through Atlassian Rovo MCP.")
    jira_mcp.add_argument("--plan", type=Path, default=Path("out/plan.json"))
    selection = jira_mcp.add_mutually_exclusive_group()
    selection.add_argument("--list", action="store_true", help="List finding numbers and titles.")
    selection.add_argument("--finding", type=int, help="Finding number from --list, starting at 1.")
    jira_mcp.add_argument("--project", help="Destination Jira project key.")
    jira_mcp.add_argument("--issue-type", help="Destination Jira issue type name or ID.")
    jira_mcp.add_argument("--site", help="Destination Jira Cloud URL if you have access to multiple sites.")
    jira_mcp.add_argument("--codex", action="store_true",
                          help="Open Codex with the handoff instead of printing it.")
    jira_mcp.set_defaults(handler=jira_mcp_command)

    args = parser.parse_args(argv)
    try:
        return args.handler(args) or 0
    except (RuntimeError, ValueError, OSError, sqlite3.OperationalError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
