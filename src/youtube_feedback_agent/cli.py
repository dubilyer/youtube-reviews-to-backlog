import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from .apify_source import fetch_reviews
from .extract import OpenAIExtractor
from .jira import JiraClient, apply_plan
from .workflow import build_plan, clean_text, validate_plan


class DemoExtractor:
    def __init__(self, fixture):
        self.fixture = fixture

    def extract(self, product, video_id, title, segments):
        return self.fixture["extractions"][video_id]

    def group(self, findings):
        return self.fixture["groups"]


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
    limit = config["max_videos_per_query"]
    if type(limit) is not int or limit < 1 or limit * len(config["search_queries"]) > 50:
        raise ValueError("The maximum across all search queries must be between 1 and 50 videos.")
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
        rows, extractor, source = fixture["rows"], DemoExtractor(fixture), "demo"
    else:
        extractor = OpenAIExtractor(env("OPENAI_API_KEY"), os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini")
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
    plan = build_plan(config["product"], rows, extractor, source)
    write_json(args.out, plan)
    print(f"Analyzed {plan['videos_analyzed']} video(s) and skipped {len(plan['skipped'])}. "
          f"Saved {len(plan['findings'])} finding(s) to {args.out}.")


def apply_command(args):
    plan = read_json(args.plan)
    if not isinstance(plan, dict):
        raise ValueError("The saved plan must be a JSON object.")
    validate_plan(plan)
    if not plan["findings"]:
        print("The plan contains no findings.")
        return
    jira = JiraClient(env("JIRA_BASE_URL"), env("JIRA_PROJECT_KEY"), env("JIRA_ISSUE_TYPE_ID"),
                      env("JIRA_EMAIL"), env("JIRA_API_TOKEN"))
    for key in apply_plan(plan, jira):
        print(f"created: {key}", flush=True)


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
    apply.set_defaults(handler=apply_command)

    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
