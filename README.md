# YouTube Feedback Agent

Find reported bugs, complaints, and feature requests in YouTube reviews, then prepare Jira issues for triage. Each issue links to the evidence and shows how many analyzed reviews mentioned the finding.

I built and maintain the [Bulk YouTube Transcript Scraper](https://apify.com/dubilyer/bulk-youtube-transcripts) that powers this workflow. Try the [YouTube playlist transcript task](https://apify.com/dubilyer/bulk-youtube-transcripts/examples/youtube-playlist-transcripts) in Apify. Read the companion article: [Turn YouTube reviewers into your free QA and product team](https://medium.com/@edwarddubilyer/turn-youtube-reviewers-into-your-free-qa-and-product-team-91e5b3eca7ee).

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

Open `out/plan.json` to see a reported offline export bug backed by two reviews and a separate PDF export request. The demo uses synthetic transcripts and recorded model responses. Its video IDs are placeholders. Demo plans are for inspection.

## Analyze real reviews

Copy `examples/product.json` and set the product name and search queries. Export `APIFY_TOKEN` and `OPENAI_API_KEY` in your shell, then run:

```sh
youtube-feedback plan --config examples/product.json
```

The Apify Actor searches YouTube and retrieves timestamped transcripts. The CLI saves the source dataset to `out/plan.transcripts.json` before analyzing it. The plan lists findings and any skipped videos. `OPENAI_MODEL` (extraction) and `OPENAI_REVIEW_MODEL` (evidence review and grouping) default to `gpt-4.1`. With `gpt-4.1-mini`, extraction missed findings and kept setup mistakes as bugs, and grouping joined findings by broad topic. A cheaper extraction model with the default review model is a reasonable middle ground. Both models must support Structured Outputs on the Responses API.

For a small live test, cap the total number of videos sent for transcript extraction:

```sh
youtube-feedback plan --config examples/product.json --max-videos 3
```

With `--max-videos`, the CLI uses the Actor's `listOnly` mode to find videos with captions in a configured language. It takes turns across search queries and requests up to the cap in distinct video IDs. Discovery rows are free, with a small Actor start fee per run. At the base rate of $1.90 per 1,000 successful transcripts, 20 cost about $0.04 before OpenAI charges. [Apify pricing](https://apify.com/dubilyer/bulk-youtube-transcripts/pricing)

Findings are ranked by the number of distinct videos that mention them. Reported defects are classified as `bug`, UX or pricing dissatisfaction as `complaint`, and requests for a change as `feature_request`. Use these categories to pick findings for QA or product triage.

Findings identify the first-party product, a named plugin, or a named integration. Use `component_aliases` in a product configuration to map names from captions to official component names. Candidates at the same transcript segment are one claim and are consolidated before review. Each reviewed candidate receives a keep or reject verdict, a reason, and a reviewed category and owner. Grouping sees the kept findings with shorter excerpts and joins only findings from different videos with the same category and owner; it names each group with one issue title. A proposed group that breaks these rules is ignored with a warning, and its findings stay separate.

The saved plan's `candidate_audit` records every extracted candidate, including rejected candidates and their caption evidence. It records the review decision, duplicate links, and the final finding ID for each candidate that contributes to the result. Jira publication uses the final `findings` array.

The [Obsidian configuration](examples/obsidian.json) is the working example. The [Cursor and Grok Build comparison](examples/cursor-grok-build.json) is experimental and can return unrelated videos.

Run the Obsidian review search in one click with the [Apify example task](https://apify.com/dubilyer/bulk-youtube-transcripts/examples/youtube-reviews-for-product-feedback).

Reuse the same transcripts when editing the prompt or comparing models:

```sh
youtube-feedback plan --config examples/product.json --transcripts out/plan.transcripts.json --out out/second-plan.json
```

Model requests use temperature 0, so reruns on the same transcripts are comparable. If you choose a model that does not accept `temperature`, remove it in `extract.py`.

## Run from GitHub Actions

Set the repository's Actions secrets `APIFY_TOKEN` and `OPENAI_API_KEY`. You can also set the Actions variables `OPENAI_MODEL` and `OPENAI_REVIEW_MODEL` to choose models.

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

Each new issue gets a `yf-<finding_id>` label. Rerunning `apply` on the same plan reuses recorded issue keys and searches the configured Jira project by label before creating an issue. The Jira account needs permission to browse and create issues in the project.

Keep the local `.jira-publications.sqlite3` journal alongside your plans. It records each create attempt before submission and protects concurrent runs that share the journal. If Jira cannot confirm an attempt, the command stops for review. After confirming the issue is absent and all other apply runs have stopped, retry that finding with `--retry-unconfirmed <finding_id>`.

Reuse the same reviewed plan to resume publication. A new analysis can assign a different ID if the finding or its evidence changes. Issues created before this change need the corresponding label to be found by JQL.

## Run the tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```
