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
"""Unit tests for groundtrace.models."""

import unittest

from groundtrace import models


class TestModels(unittest.TestCase):
    """Tests for URL normalization and core data models."""

    def test_normalize_url(self) -> None:
        self.assertEqual(
            models.normalize_url("https://www.example.com/docs/"),
            "example.com/docs",
        )
        self.assertEqual(
            models.normalize_url("http://example.com/docs"),
            "example.com/docs",
        )
        self.assertEqual(
            models.normalize_url("www.example.com/docs/"),
            "example.com/docs",
        )
        self.assertEqual(
            models.normalize_url(
                "https://docs.cloud.google.com/resource-manager/docs/creating-managing-projects"
            ),
            models.normalize_url(
                "https://cloud.google.com/resource-manager/docs/creating-managing-projects"
            ),
        )
        self.assertEqual(models.normalize_url(""), "")

    def test_search_result_normalized_url(self) -> None:
        result = models.SearchResult(
            rank=1,
            url="https://www.cloud.google.com/docs/create-project/",
            title="Create Project",
        )
        self.assertEqual(
            result.normalized_url,
            "cloud.google.com/docs/create-project",
        )

    def test_outcome_descriptions(self) -> None:
        for outcome in models.AuditOutcome:
            self.assertTrue(outcome.description)


if __name__ == "__main__":
    unittest.main()
