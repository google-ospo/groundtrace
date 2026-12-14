# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for groundtrace.audit."""

import unittest

from groundtrace import audit
from groundtrace import cli
from groundtrace import clients
from groundtrace import models


class RecordingSearchClient(clients.BaseSearchClient):
    """Test helper that records the search query passed to Step 2."""

    def __init__(self, results: list[models.SearchResult]):
        self.results = results
        self.recorded_queries: list[str] = []

    def search(
        self, query: str, num_results: int = clients.DEFAULT_SEARCH_RESULTS
    ) -> list[models.SearchResult]:
        self.recorded_queries.append(query)
        return self.results[:num_results]


class TestAudit(unittest.TestCase):
    """Tests the 2-step flow and 3-bucket classification."""

    def test_step_2_uses_gemini_emitted_search_query(self) -> None:
        trace = models.GroundedSearchTrace(
            prompt="how do I make a cloud project",
            search_queries=["google cloud console create project steps"],
            cited_urls=["https://cloud.google.com/docs/create-project"],
            answer="Open Cloud Console.",
        )
        agent_client = clients.MockGroundedAgentClient(custom_trace=trace)
        search_client = RecordingSearchClient(
            results=[
                models.SearchResult(
                    rank=1,
                    url="https://cloud.google.com/docs/create-project",
                    title="Create Project",
                )
            ]
        )

        report = audit.run_audit(
            prompt="how do I make a cloud project",
            target_url="https://cloud.google.com/docs/create-project",
            agent_client=agent_client,
            search_client=search_client,
        )

        self.assertEqual(
            search_client.recorded_queries,
            ["google cloud console create project steps"],
        )
        self.assertEqual(
            report.executed_search_query,
            "google cloud console create project steps",
        )
        self.assertEqual(
            report.outcome, models.AuditOutcome.SHOWED_UP_AND_USED
        )

    def test_step_2_falls_back_to_prompt_when_no_search_queries(self) -> None:
        trace = models.GroundedSearchTrace(
            prompt="how do I make a cloud project",
            search_queries=[],
            cited_urls=[],
            answer="Open the Google Cloud Console to create a project.",
        )
        agent_client = clients.MockGroundedAgentClient(custom_trace=trace)
        search_client = RecordingSearchClient(
            results=[
                models.SearchResult(
                    rank=3,
                    url="https://docs.cloud.google.com/resource-manager/docs/creating-managing-projects",
                    title="google.com",
                )
            ]
        )

        report = audit.run_audit(
            prompt="how do I make a cloud project",
            target_url="https://cloud.google.com/resource-manager/docs/creating-managing-projects",
            agent_client=agent_client,
            search_client=search_client,
        )

        self.assertEqual(
            search_client.recorded_queries,
            ["how do I make a cloud project"],
        )
        self.assertEqual(
            report.outcome, models.AuditOutcome.SHOWED_UP_NOT_USED
        )
        formatted = audit.format_report(report)
        self.assertIn("GenAI response:", formatted)
        self.assertIn(
            "Open the Google Cloud Console to create a project.",
            formatted,
        )
        self.assertIn("<-- YOUR URL", formatted)

    def test_bucket_1_showed_up_and_used(self) -> None:
        preset = clients.PRESET_SCENARIOS["showed_up_and_used"]
        report = audit.run_audit(
            prompt=preset["prompt"],
            target_url=preset["target_url"],
            agent_client=clients.MockGroundedAgentClient("showed_up_and_used"),
            search_client=clients.MockSearchClient("showed_up_and_used"),
        )
        self.assertEqual(
            report.outcome, models.AuditOutcome.SHOWED_UP_AND_USED
        )
        formatted = audit.format_report(report)
        self.assertIn(
            "Your URL showed up in the search (rank #1) and the GenAI used it.",
            formatted,
        )

    def test_bucket_2_showed_up_not_used(self) -> None:
        preset = clients.PRESET_SCENARIOS["showed_up_not_used"]
        report = audit.run_audit(
            prompt=preset["prompt"],
            target_url=preset["target_url"],
            agent_client=clients.MockGroundedAgentClient("showed_up_not_used"),
            search_client=clients.MockSearchClient("showed_up_not_used"),
        )
        self.assertEqual(
            report.outcome, models.AuditOutcome.SHOWED_UP_NOT_USED
        )
        self.assertIsNotNone(report.target_result)
        formatted = audit.format_report(report)
        self.assertIn(
            "Your URL showed up in the search (rank #2) and the GenAI didn't use it.",
            formatted,
        )
        self.assertIn(
            "What the GenAI used instead:",
            formatted,
        )

    def test_bucket_3_did_not_show_up(self) -> None:
        preset = clients.PRESET_SCENARIOS["did_not_show_up"]
        report = audit.run_audit(
            prompt=preset["prompt"],
            target_url=preset["target_url"],
            agent_client=clients.MockGroundedAgentClient("did_not_show_up"),
            search_client=clients.MockSearchClient("did_not_show_up"),
        )
        self.assertEqual(report.outcome, models.AuditOutcome.DID_NOT_SHOW_UP)
        self.assertIsNone(report.target_result)
        formatted = audit.format_report(report)
        self.assertIn("Your URL did not show up in the search", formatted)

    def test_cli_common_parser_top_k(self) -> None:
        parser = cli.build_parser()
        audit_args = parser.parse_args(
            ["audit", "-p", "test prompt", "-u", "https://example.com", "-k", "3"]
        )
        self.assertEqual(audit_args.top_k, 3)

        demo_args = parser.parse_args(["demo", "--top-k", "7"])
        self.assertEqual(demo_args.top_k, 7)


if __name__ == "__main__":
    unittest.main()
