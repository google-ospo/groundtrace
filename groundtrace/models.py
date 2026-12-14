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
"""Data models for GroundTrace."""

from __future__ import annotations

import dataclasses
import enum
from urllib import parse


def normalize_url(url: str) -> str:
    """Normalizes a URL for comparison by stripping scheme, 'www.', and trailing slash.

    Args:
        url: The raw URL string to normalize.

    Returns:
        A normalized URL string (e.g., 'example.com/docs').
    """
    if not url:
        return ""
    parsed = parse.urlparse(url.strip())
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if not netloc and parsed.path:
        parts = parsed.path.split("/", 1)
        netloc = parts[0].lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = "/" + parts[1] if len(parts) > 1 else ""
    else:
        path = parsed.path

    if netloc == "docs.cloud.google.com":
        netloc = "cloud.google.com"

    path = path.rstrip("/")
    return f"{netloc}{path}"


class AuditOutcome(str, enum.Enum):
    """The 3 possible outcomes from comparing Step 1 (Gemini) and Step 2 (Search)."""

    SHOWED_UP_AND_USED = "SHOWED_UP_AND_USED"
    SHOWED_UP_NOT_USED = "SHOWED_UP_NOT_USED"
    DID_NOT_SHOW_UP = "DID_NOT_SHOW_UP"

    @property
    def description(self) -> str:
        """Returns a plain-English summary of the outcome."""
        descriptions = {
            AuditOutcome.SHOWED_UP_AND_USED: (
                "Your URL showed up in the search and the GenAI used it."
            ),
            AuditOutcome.SHOWED_UP_NOT_USED: (
                "Your URL showed up in the search and the GenAI didn't use it."
            ),
            AuditOutcome.DID_NOT_SHOW_UP: (
                "Your URL did not show up in the search."
            ),
        }
        return descriptions.get(self, "")


@dataclasses.dataclass
class GroundedSearchTrace:
    """Output of Step 1: running a prompt through a search-grounded GenAI model."""

    prompt: str
    search_queries: list[str] = dataclasses.field(default_factory=list)
    cited_urls: list[str] = dataclasses.field(default_factory=list)
    answer: str = ""


@dataclasses.dataclass
class SearchResult:
    """A single search result from Step 2 (running the model's search query)."""

    rank: int
    url: str
    title: str = ""

    @property
    def normalized_url(self) -> str:
        """Returns the normalized URL for matching."""
        return normalize_url(self.url)


@dataclasses.dataclass
class AuditReport:
    """Combined result of Step 1 (Grounded GenAI) and Step 2 (Search on GenAI's query)."""

    prompt: str
    target_url: str
    outcome: AuditOutcome
    trace: GroundedSearchTrace
    executed_search_query: str
    search_results: list[SearchResult] = dataclasses.field(default_factory=list)
    target_result: SearchResult | None = None

    @property
    def normalized_target_url(self) -> str:
        """Returns the normalized target URL."""
        return normalize_url(self.target_url)
