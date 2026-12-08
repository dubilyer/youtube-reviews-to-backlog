# YouTube Feedback Agent

Find product complaints and feature requests in YouTube reviews, then prepare Jira issues for triage. Each issue includes a timestamped link to the relevant part of the review.

## Try it locally

Requires Python 3.9 or later. To run directly from the checkout:

```sh
PYTHONPATH=src python3 -m youtube_feedback_agent.cli plan --config examples/product.json --demo examples/demo.json
```

To install the `youtube-feedback` command in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
youtube-feedback plan --config examples/product.json --demo examples/demo.json
```

Open `out/plan.json` to see an offline export complaint backed by two reviews and a separate PDF export request. The demo uses synthetic transcripts and recorded model responses. Its video IDs are placeholders. Demo plans are for inspection and cannot be applied to Jira.

## Analyze real reviews

Copy `examples/product.json` and set the product name and search queries. Export `APIFY_TOKEN` and `OPENAI_API_KEY` in your shell, then run:

```sh
youtube-feedback plan --config examples/product.json
```

The Apify Actor searches YouTube and retrieves timestamped transcripts. The CLI saves the source dataset to `out/plan.transcripts.json` before analyzing it. The plan lists findings and any skipped videos. `OPENAI_MODEL` defaults to `gpt-4.1-mini`. The model must support Structured Outputs on the Responses API.

For a small live test, cap the total number of videos sent for transcript extraction:

```sh
youtube-feedback plan --config examples/product.json --max-videos 3
```

The cap covers all search queries in that run. When several queries share a cap below their combined limit, the CLI first uses the Actor's `listOnly` mode to find captioned videos. It then requests transcripts for up to the specified number of distinct video IDs. The Actor charges for successful transcripts and lists a small per-run start fee.

Reuse the same transcripts when editing the prompt or comparing models:

```sh
youtube-feedback plan --config examples/product.json --transcripts out/plan.transcripts.json --out out/second-plan.json
```

## Run from GitHub Actions

Set the repository's Actions secrets `APIFY_TOKEN` and `OPENAI_API_KEY`. You can also set the Actions variable `OPENAI_MODEL` to choose a model.

Open **Actions → Collect YouTube reviews → Run workflow**. Select a product configuration from `examples/` and set a total video cap. The defaults are Obsidian and ten videos. Download the plan JSON from the run's **reviews-backlog** artifact. Publish findings from that plan in a separate interactive session.

## Publish one finding through Atlassian Rovo MCP

Register the official Atlassian Rovo MCP server in Codex once and complete the Atlassian OAuth sign-in when prompted. If you need to sign in separately, run `codex mcp login atlassian`. See the [Atlassian setup guide](https://developer.atlassian.com/cloud/rovo-mcp/guides/getting-started/).

```sh
codex mcp add atlassian --url https://mcp.atlassian.com/v2/mcp
```

List the findings, then pick a finding number and your Jira project and issue type:

```sh
youtube-feedback jira-mcp --plan out/plan.json --list
youtube-feedback jira-mcp --plan out/plan.json --finding 1 --project DEMO --issue-type Bug --codex
```

For a plan with one finding, you can omit `--finding`. To select a Jira site explicitly, pass `--site https://example.atlassian.net`. Omit `--codex` to print the prompt and paste it into another interactive client connected to Atlassian Rovo MCP.

The client reads the create fields for the selected project and issue type. It asks for any missing required values and shows the draft with timestamped evidence links. Approve the draft in the session to create one issue and get its Jira key. Jira access comes from the connected Atlassian account.

## Create Jira issues via REST in a configured project

Review the saved plan. Export `JIRA_BASE_URL` (your `https://example.atlassian.net` site), `JIRA_PROJECT_KEY`, `JIRA_ISSUE_TYPE_ID`, `JIRA_EMAIL`, and `JIRA_API_TOKEN`. Use a test project and an issue type that allows the description and labels fields on creation.

```sh
youtube-feedback apply --plan out/plan.json
```

Run `apply` once for the reviewed plan. It prints each newly created Jira issue key. A second application creates new issues for the same findings. After a partial failure, check which issues Jira received before submitting the remaining findings.

## Run the tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```
