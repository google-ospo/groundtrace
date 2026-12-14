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
"""Unit tests for groundtrace.clients."""

import unittest

from groundtrace import clients


class TestClients(unittest.TestCase):
    """Tests for Gemini response parsing and mock clients."""

    def test_parse_gemini_grounding_response(self) -> None:
        raw_response = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Visit the Open Source Portal."}]
                    },
                    "groundingMetadata": {
                        "webSearchQueries": ["google open source portal"],
                        "groundingChunks": [
                            {
                                "web": {
                                    "uri": "https://opensource.google/docs/releasing",
                                    "title": "opensource.google",
                                }
                            },
                            {
                                "web": {
                                    "uri": "https://example.com/unused-chunk",
                                    "title": "example.com",
                                }
                            },
                        ],
                        "groundingSupports": [
                            {
                                "segment": {
                                    "text": "Visit the Open Source Portal."
                                },
                                "groundingChunkIndices": [0],
                            }
                        ],
                    },
                }
            ]
        }
        trace = clients.parse_gemini_grounding_response(
            prompt="how to open source",
            data=raw_response,
            resolve_redirects=False,
        )
        self.assertEqual(trace.answer, "Visit the Open Source Portal.")
        self.assertEqual(trace.search_queries, ["google open source portal"])
        self.assertEqual(
            trace.cited_urls,
            ["https://opensource.google/docs/releasing"],
        )

    def test_parse_gemini_grounding_response_extracts_text_urls(self) -> None:
        raw_response = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "See https://cloud.google.com/resource-manager/docs/creating-managing-projects. "
                                    "Or open [Console](https://console.cloud.google.com/)."
                                )
                            }
                        ]
                    }
                }
            ]
        }
        trace = clients.parse_gemini_grounding_response(
            prompt="how do I make a cloud project",
            data=raw_response,
            resolve_redirects=False,
        )
        self.assertEqual(trace.search_queries, [])
        self.assertEqual(
            trace.cited_urls,
            [
                "https://cloud.google.com/resource-manager/docs/creating-managing-projects",
                "https://console.cloud.google.com/",
            ],
        )

    def test_resolve_redirect_url_non_redirect_passthrough(self) -> None:
        canonical = "https://cloud.google.com/docs/create-project"
        self.assertEqual(clients.resolve_redirect_url(canonical), canonical)

    def test_parse_gemini_search_results(self) -> None:
        raw_response = {
            "candidates": [
                {
                    "groundingMetadata": {
                        "groundingChunks": [
                            {
                                "web": {
                                    "uri": "https://medium.com/devops-daily/easy-gcp-setup-2020",
                                    "title": "Easy Google Cloud Setup",
                                }
                            },
                            {
                                "web": {
                                    "uri": "https://cloud.google.com/docs/create-project",
                                    "title": "Creating and Managing Projects",
                                }
                            },
                            {
                                "web": {
                                    "uri": "https://www.cloud.google.com/docs/create-project/",
                                    "title": "Duplicate URL",
                                }
                            },
                        ]
                    }
                }
            ]
        }
        results = clients.parse_gemini_search_results(
            data=raw_response,
            num_results=5,
            resolve_redirects=False,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].rank, 1)
        self.assertEqual(
            results[0].url,
            "https://medium.com/devops-daily/easy-gcp-setup-2020",
        )
        self.assertEqual(results[1].rank, 2)
        self.assertEqual(
            results[1].url,
            "https://cloud.google.com/docs/create-project",
        )


if __name__ == "__main__":
    unittest.main()
