import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from io import BytesIO, StringIO
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from youtube_feedback_agent.apify_source import fetch_reviews
from youtube_feedback_agent.cli import DemoExtractor, main
from youtube_feedback_agent.extract import OpenAIExtractor
from youtube_feedback_agent.http import ApiError, request_json
from youtube_feedback_agent.jira import JiraClient, apply_plan
from youtube_feedback_agent.workflow import build_plan, validate_plan


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def sample_plan(source="transcripts"):
    fixture = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
    return build_plan("Example Notes", fixture["rows"], DemoExtractor(fixture), source)


class FeedbackTests(unittest.TestCase):
    def test_demo_cli_groups_two_sources_and_preserves_timestamps(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            code = main(["plan", "--config", str(EXAMPLES / "product.json"),
                         "--demo", str(EXAMPLES / "demo.json"), "--out", str(path)])
            self.assertEqual(code, 0)
            plan = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(plan["videos_analyzed"], 2)
            self.assertEqual(plan["skipped"][0]["reason"], "NO_CAPTIONS")
            self.assertEqual(len(plan["findings"]), 2)
            self.assertEqual([finding["mentions"] for finding in plan["findings"]], [2, 1])
            self.assertEqual([item["start_seconds"] for item in plan["findings"][0]["evidence"]],
                             [28.4, 113.2])
            with patch("youtube_feedback_agent.cli.JiraClient") as jira_client:
                self.assertEqual(main(["apply", "--plan", str(path)]), 1)
                jira_client.assert_not_called()
            with redirect_stderr(StringIO()) as output:
                self.assertEqual(main(["jira-mcp", "--plan", str(path), "--list"]), 1)
            self.assertIn("real transcript input", output.getvalue())

    def test_rejects_reference_to_segment_outside_transcript(self):
        fixture = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
        fixture["extractions"]["demoVideo01"][0]["evidence_ids"] = [90]
        with self.assertRaisesRegex(ValueError, "unknown transcript segment"):
            build_plan("Example Notes", fixture["rows"], DemoExtractor(fixture), "transcripts")

    def test_mixed_model_group_yields_separate_findings_with_matching_evidence(self):
        fixture = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
        fixture["groups"] = [[0, 1, 2]]

        plan = build_plan("Example Notes", fixture["rows"], DemoExtractor(fixture), "transcripts")

        self.assertEqual([item["kind"] for item in plan["findings"]], ["bug", "feature_request"])
        self.assertEqual([[source["start_seconds"] for source in item["evidence"]]
                          for item in plan["findings"]], [[28.4, 113.2], [75.1]])

    def test_grouping_keeps_findings_the_model_leaves_ungrouped(self):
        fixture = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
        fixture["groups"] = [[0, 2]]

        plan = build_plan("Example Notes", fixture["rows"], DemoExtractor(fixture), "transcripts")

        self.assertEqual(plan, sample_plan())

    def test_cli_saves_separate_findings_when_grouping_is_ambiguous(self):
        fixture = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
        fixture["groups"] = [[0, 2], [0, 99]]
        with tempfile.TemporaryDirectory() as root:
            demo_path = Path(root) / "fixture.json"
            plan_path = Path(root) / "plan.json"
            demo_path.write_text(json.dumps(fixture), encoding="utf-8")
            with redirect_stderr(StringIO()) as stderr:
                code = main(["plan", "--config", str(EXAMPLES / "product.json"),
                             "--demo", str(demo_path), "--out", str(plan_path)])
            self.assertEqual(code, 0)
            plan = json.loads(plan_path.read_text(encoding="utf-8"))

        self.assertEqual([finding["mentions"] for finding in plan["findings"]], [1, 1, 1])
        self.assertEqual([finding["title"] for finding in plan["findings"]], [
            finding["title"] for findings in fixture["extractions"].values() for finding in findings
        ])
        self.assertIn("Ignored 2", plan["warnings"][0])
        self.assertIn(plan["warnings"][0], stderr.getvalue())

    def test_videos_are_analyzed_concurrently_and_keep_input_order(self):
        fixture = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
        barrier = Barrier(2, timeout=5)

        class ConcurrentExtractor(DemoExtractor):
            def extract(self, product, video_id, title, segments):
                barrier.wait()
                return super().extract(product, video_id, title, segments)

        plan = build_plan("Example Notes", fixture["rows"], ConcurrentExtractor(fixture), "transcripts")

        self.assertEqual(plan, sample_plan())

    def test_repeated_subtitles_yield_one_link_per_video(self):
        fixture = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
        fixture["rows"][0]["segments"].append({"start": 31.4, "text": "It did not export."})
        complaint = fixture["extractions"]["demoVideo01"][0]
        complaint["evidence_ids"] = [2, 0, 2]
        fixture["extractions"]["demoVideo01"].append({**complaint, "evidence_ids": [2]})
        fixture["groups"] = [[1], [0, 2, 3]]

        plan = build_plan("Example Notes", fixture["rows"], DemoExtractor(fixture), "transcripts")

        self.assertEqual([(source["video_id"], source["start_seconds"])
                          for source in plan["findings"][0]["evidence"]],
                         [("demoVideo01", 28.4), ("demoVideo02", 113.2)])

    @patch("youtube_feedback_agent.apify_source.request_json")
    def test_uses_apify_search_input_and_reads_dataset(self, request):
        rows = [{"status": "error", "error": {"code": "NO_CAPTIONS"}}]
        request.side_effect = [{"data": {"status": "SUCCEEDED", "id": "run",
                                          "defaultDatasetId": "dataset"}}, rows]
        result = fetch_reviews({"search_queries": ["Example Notes review"],
                                "max_videos_per_query": 5, "languages": ["en"]}, "test-token")
        self.assertEqual(result, rows)
        self.assertEqual(request.call_args_list[0].args[3]["searchQueries"], ["Example Notes review"])
        self.assertIn("/datasets/dataset/items?", request.call_args_list[1].args[1])

    @patch("youtube_feedback_agent.apify_source.run_actor")
    def test_apify_shared_limit_is_applied_before_requesting_transcripts(self, run):
        def listed(video_id, query, languages):
            return {"status": "listed", "videoId": video_id, "availableLanguages": languages,
                    "source": {"input": query}}

        review, problems = "Example Notes review", "Example Notes complaints"
        candidates = [
            listed("demoVideo01", review, []),
            listed("demoVideo02", review, ["fr"]),
            listed("demoVideo03", review, ["en"]),
            listed("demoVideo05", review, ["en"]),
            listed("demoVideo03", problems, ["en"]),
            listed("demoVideo04", problems, ["de"]),
            {"status": "error", "input": problems, "error": {"code": "UPSTREAM_ERROR"}},
        ]
        config = {"search_queries": [review, problems], "max_videos_per_query": 5, "languages": ["en", "de"]}
        run.side_effect = [candidates, []]
        skipped = fetch_reviews(config, "token", max_videos=2)
        discovery, extraction = [call.args for call in run.call_args_list]
        self.assertEqual(discovery[0]["searchQueries"], config["search_queries"])
        self.assertTrue(discovery[0]["listOnly"])
        self.assertEqual(extraction[0]["videos"], ["demoVideo03", "demoVideo04"])
        self.assertNotIn("searchQueries", extraction[0])
        self.assertTrue(extraction[0]["strictLanguage"])
        self.assertEqual(extraction[2], 2)
        self.assertEqual([row["error"]["code"] for row in skipped],
                         ["NO_CAPTIONS", "LANGUAGE_NOT_AVAILABLE", "UPSTREAM_ERROR"])

    @patch("youtube_feedback_agent.apify_source.run_actor")
    def test_apify_single_query_filters_before_requesting_transcripts(self, run):
        config = {"search_queries": ["Example Notes review"],
                  "max_videos_per_query": 5, "languages": ["en"]}
        run.side_effect = [[
            {"status": "listed", "videoId": "demoVideo01", "availableLanguages": []},
            {"status": "listed", "videoId": "demoVideo02", "availableLanguages": ["en"]},
        ], []]
        fetch_reviews(config, "token", max_videos=1)
        discovery, extraction = [call.args for call in run.call_args_list]
        self.assertEqual(discovery[0]["maxVideosPerSource"], 5)
        body, _, dataset_limit = extraction
        self.assertEqual(body["videos"], ["demoVideo02"])
        self.assertEqual(dataset_limit, 1)
        self.assertNotIn("listOnly", body)

    @patch("youtube_feedback_agent.extract.request_json")
    def test_extract_request_and_response_use_structured_outputs(self, request):
        request.return_value = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": '{"findings": []}'},
        ]}]}
        extractor = OpenAIExtractor("test-token", "gpt-4.1-mini")
        result = extractor.extract("Example Notes", "demoVideo01", "Review", [])
        self.assertEqual(result, [])
        body = request.call_args.args[3]
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertFalse(body["store"])
        self.assertTrue(request.call_args.kwargs["retry_429"])

    @patch("youtube_feedback_agent.http.time.sleep")
    @patch("youtube_feedback_agent.http.build_opener")
    def test_http_retries_a_rate_limit_once_when_enabled(self, build_opener, sleep):
        headers = Message()
        headers["Retry-After"] = "3"
        url = "https://example.com"
        opener = build_opener.return_value
        opener.open.side_effect = [
            HTTPError(url, 429, "Rate limited", headers, BytesIO()),
            HTTPError(url, 429, "Rate limited", headers, BytesIO()),
        ]
        with self.assertRaisesRegex(ApiError, "HTTP 429"):
            request_json("POST", url, "test", retry_429=True)
        self.assertEqual(opener.open.call_count, 2)
        sleep.assert_called_once_with(3)

    @patch("youtube_feedback_agent.jira.request_json")
    def test_jira_payload_uses_timestamped_adf_links(self, request):
        request.return_value = {"key": "TRIAGE-1"}
        jira = JiraClient("https://example.atlassian.net", "TRIAGE", "10001", "a@example.com", "token")
        plan = sample_plan()
        finding = plan["findings"][0]
        self.assertEqual(jira.create("Example Notes", finding, videos_analyzed=plan["videos_analyzed"]), "TRIAGE-1")
        fields = request.call_args.args[3]["fields"]
        self.assertEqual(fields["project"], {"key": "TRIAGE"})
        self.assertIn(f"yf-{finding['id']}", fields["labels"])
        self.assertIn("Mentioned in 2 of 2 analyzed reviews.", json.dumps(fields["description"]))
        node = fields["description"]["content"][-1]["content"][0]
        self.assertEqual(node["marks"][0]["attrs"]["href"], "https://www.youtube.com/watch?v=demoVideo02&t=113s")

    @patch("youtube_feedback_agent.jira.request_json")
    def test_apply_reuses_jql_matches_and_local_publication_keys(self, request):
        jira = JiraClient("https://example.atlassian.net", "TRIAGE", "10001", "a@example.com", "token")
        plan = sample_plan()
        request.side_effect = [{"issues": [{"key": "TRIAGE-1"}]}, {"issues": []}, {"key": "TRIAGE-2"}]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "publications.sqlite3"
            self.assertEqual(list(apply_plan(plan, jira, state_path=path)), ["TRIAGE-1", "TRIAGE-2"])
            self.assertEqual(list(apply_plan(plan, jira, state_path=path)), ["TRIAGE-1", "TRIAGE-2"])

        self.assertEqual([call.args[0] for call in request.call_args_list], ["GET", "GET", "POST"])
        url = urlsplit(request.call_args_list[0].args[1])
        self.assertTrue(url.path.endswith("/search/jql"))
        self.assertIn(f'yf-{plan["findings"][0]["id"]}', parse_qs(url.query)["jql"][0])

    def test_apply_reconciles_an_unconfirmed_create_without_retrying_it(self):
        jira = Mock(base="https://example.atlassian.net", project="TRIAGE")
        jira.find_published.return_value = None
        jira.create.side_effect = ApiError("timeout")
        plan = sample_plan()
        plan["findings"] = plan["findings"][:1]

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "publications.sqlite3"
            with self.assertRaisesRegex(ApiError, "timeout"):
                list(apply_plan(plan, jira, state_path=path))
            with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
                list(apply_plan(plan, jira, state_path=path))
            jira.find_published.return_value = "TRIAGE-1"
            self.assertEqual(list(apply_plan(plan, jira, state_path=path)), ["TRIAGE-1"])
        jira.create.assert_called_once()

    def test_apply_resumes_after_a_definitive_rejection(self):
        jira = Mock(base="https://example.atlassian.net", project="TRIAGE")
        jira.find_published.return_value = None
        jira.create.side_effect = ["TRIAGE-1", ApiError("bad input", 400), "TRIAGE-2"]
        plan = sample_plan()

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "publications.sqlite3"
            with self.assertRaisesRegex(ApiError, "bad input"):
                list(apply_plan(plan, jira, state_path=path))
            self.assertEqual(list(apply_plan(plan, jira, state_path=path)), ["TRIAGE-1", "TRIAGE-2"])
        self.assertEqual([call.args[1]["id"] for call in jira.create.call_args_list],
                         [plan["findings"][0]["id"], plan["findings"][1]["id"], plan["findings"][1]["id"]])

    def test_apply_can_retry_one_uncertain_create_after_explicit_confirmation(self):
        jira = Mock(base="https://example.atlassian.net", project="TRIAGE")
        jira.find_published.return_value = None
        jira.create.side_effect = [ApiError("timeout"), "TRIAGE-1"]
        plan = sample_plan()
        plan["findings"] = plan["findings"][:1]
        finding_id = plan["findings"][0]["id"]

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "publications.sqlite3"
            with self.assertRaisesRegex(ApiError, "timeout"):
                list(apply_plan(plan, jira, state_path=path))
            self.assertEqual(
                list(apply_plan(plan, jira, state_path=path, retry_unconfirmed=finding_id)),
                ["TRIAGE-1"],
            )
        self.assertEqual(jira.create.call_count, 2)

    def test_plan_missing_findings_gets_a_clear_validation_error(self):
        plan = sample_plan()
        del plan["findings"]
        with self.assertRaisesRegex(ValueError, "findings array"):
            validate_plan(plan)

    def test_jira_mcp_lists_findings_and_requires_a_selection(self):
        plan = sample_plan()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            args = ["jira-mcp", "--plan", str(path)]

            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main([*args, "--list"]), 0)
            self.assertEqual(output.getvalue().splitlines(), [
                f"{number}. [{finding['kind']}] {finding['title']} ({finding['mentions']}/2 reviews)"
                for number, finding in enumerate(plan["findings"], start=1)
            ])
            with redirect_stderr(StringIO()) as output:
                self.assertEqual(main(args), 1)
            self.assertIn("--finding", output.getvalue())

    @patch("youtube_feedback_agent.cli.subprocess.run")
    @patch("youtube_feedback_agent.cli.shutil.which", return_value="/bin/codex")
    def test_jira_mcp_opens_codex_with_only_the_selected_finding(self, _which, run):
        plan = sample_plan()
        finding = plan["findings"][1]
        site = "https://example.atlassian.net"
        run.return_value.returncode = 7
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            code = main(["jira-mcp", "--plan", str(path), "--finding", "2", "--project", "DEMO",
                         "--issue-type", "Feature Request", "--site", site, "--codex"])

        self.assertEqual(code, 7)
        run.assert_called_once()
        executable, allowlist_flag, allowlist_config, approval_flag, approval_config, prompt = run.call_args.args[0]
        self.assertEqual(executable, "/bin/codex")
        self.assertEqual((allowlist_flag, approval_flag), ("-c", "-c"))
        self.assertIn('"executeRead"', allowlist_config)
        self.assertNotIn('"executeWrite"', allowlist_config)
        self.assertIn('createJiraIssue.approval_mode="prompt"', approval_config)
        data = json.loads(prompt.split("```json\n")[1].split("\n```")[0])
        self.assertEqual(data["destination"], {"site": site, "project": "DEMO",
                                               "issue_type": "Feature Request"})
        self.assertEqual(data["finding"]["title"], finding["title"])
        self.assertEqual((data["finding"]["mentions"], data["finding"]["videos_analyzed"]), (1, 2))
        self.assertEqual(data["finding"]["evidence"][0]["url"], finding["evidence"][0]["url"])
        self.assertNotIn(plan["findings"][0]["title"], prompt)
        self.assertIn("Wait for explicit approval in a new user message", prompt)
