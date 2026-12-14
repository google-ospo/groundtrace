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
"""Step 1 (Grounded GenAI) and Step 2 (Search) clients for GroundTrace."""

from __future__ import annotations

import abc
from concurrent import futures
import json
import os
import re
import sys
from urllib import error
from urllib import parse
from urllib import request

from groundtrace import models

DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
DEFAULT_SEARCH_MODEL = "gemini-flash-lite-latest"
STEP1_TIMEOUT_SECONDS = 360.0
STEP2_TIMEOUT_SECONDS = 120.0
REDIRECT_TIMEOUT_SECONDS = 5.0
MAX_REDIRECT_WORKERS = 8
DEFAULT_SEARCH_RESULTS = 10
REDIRECT_HOST_SUBSTRING = "vertexaisearch.cloud.google.com/grounding-api-redirect"
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\)\]\>\"\'`]+")
_REDIRECT_CACHE: dict[str, str] = {}


def extract_urls_from_text(text: str) -> list[str]:
    """Extracts HTTP(S) URLs written directly inside a model response string.

    Args:
        text: The model's plain-text or markdown response.

    Returns:
        A deduplicated list of URLs found in the text.
    """
    if not text:
        return []
    found: list[str] = []
    for raw_match in _URL_IN_TEXT_RE.findall(text):
        cleaned = raw_match.rstrip(".,;:!?")
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return found


def resolve_redirect_url(
    url: str,
    timeout: float = REDIRECT_TIMEOUT_SECONDS,
    force: bool = False,
) -> str:
    """Resolves a redirect URL to its final canonical destination.

    Gotcha: In the google-genai SDK, `grounding_metadata.grounding_chunks[i].web.uri`
    often returns an opaque redirect URL (`https://vertexaisearch.cloud.google.com/grounding-api-redirect/...`)
    rather than the final destination URL, while `.title` only holds the domain name
    (e.g. `cloud.google.com`). To compare the cited URLs against the user's `--url`,
    we must follow the HTTP redirect to recover the canonical webpage URL.

    Args:
        url: The URL to resolve.
        timeout: Maximum time in seconds to wait for redirect resolution.
        force: If True, follows HTTP redirects even for non-grounding-redirect URLs.

    Returns:
        The resolved destination URL, or the original URL if resolution fails.
    """
    if not url:
        return url
    if not force and REDIRECT_HOST_SUBSTRING not in url:
        return url
    if url in _REDIRECT_CACHE:
        return _REDIRECT_CACHE[url]
    resolved = url
    try:
        req = request.Request(url, method="HEAD")
        with request.urlopen(req, timeout=timeout) as response:
            resolved = response.geturl() or url
    except Exception:
        try:
            req = request.Request(url, method="GET")
            with request.urlopen(req, timeout=timeout) as response:
                resolved = response.geturl() or url
        except Exception:
            resolved = url
    _REDIRECT_CACHE[url] = resolved
    return resolved


def _resolve_redirect_urls_batch(urls: list[str], resolve_redirects: bool) -> list[str]:
    """Resolves a list of URLs concurrently when redirect resolution is enabled."""
    if not resolve_redirects or not urls:
        return list(urls)
    max_workers = min(MAX_REDIRECT_WORKERS, len(urls))
    with futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(resolve_redirect_url, urls))


def _post_gemini_generate_content(
    api_key: str,
    model_name: str,
    prompt_text: str,
    timeout: float = STEP2_TIMEOUT_SECONDS,
    thinking_level: str | None = None,
) -> dict:
    """Sends a grounded generateContent request to the Gemini API.

    Args:
        api_key: The Gemini API key.
        model_name: The Gemini model ID (e.g. 'gemini-flash-latest').
        prompt_text: The prompt string to send.
        timeout: Request timeout in seconds.
        thinking_level: Optional thinking level ('LOW', 'MEDIUM', 'HIGH').
            When None, uses the model's default thinking configuration.

    Returns:
        The parsed JSON response dictionary.

    Raises:
        RuntimeError: If the Gemini API returns an HTTP, network, or timeout error.
    """
    clean_model = model_name.removeprefix("models/")
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{clean_model}:generateContent?key={parse.quote(api_key)}"
    )
    payload: dict = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "tools": [{"google_search": {}}],
    }
    if thinking_level is not None:
        payload["generationConfig"] = {
            "thinkingConfig": {
                "thinkingLevel": thinking_level,
            },
        }
    req = request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        body = ""
        try:
            raw_body = exc.read().decode("utf-8", errors="replace")
            parsed_err = json.loads(raw_body)
            body = parsed_err.get("error", {}).get("message", raw_body)
        except Exception:
            body = str(exc)
        raise RuntimeError(
            f"Gemini API HTTP {exc.code} ({clean_model}): {body}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(f"Gemini API network error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(
            f"Gemini API request timed out after {timeout:.0f}s ({clean_model})."
        ) from exc


class BaseGroundedAgentClient(abc.ABC):
    """Step 1 interface: runs a prompt through a search-grounded GenAI model."""

    @abc.abstractmethod
    def run_grounded_search(self, prompt: str) -> models.GroundedSearchTrace:
        """Executes a prompt with search grounding enabled.

        Args:
            prompt: The natural-language question to send to the model.

        Returns:
            A GroundedSearchTrace containing the model's answer, emitted search
            queries, and cited canonical URLs.
        """


class GeminiGroundingClient(BaseGroundedAgentClient):
    """Live Step 1 client using the Gemini API with Google Search Grounding.

    Note on API payload vs. server internals:
    When Gemini runs Google Search Grounding on the server, the model receives
    multiple candidate web results from Google Search, but `grounding_chunks` in
    the public API response only includes the subset of web pages that the model
    actually cited in its answer text (uncited search results are pruned before
    the API response is returned). Because of this, GroundTrace captures
    `web_search_queries` and `cited_urls` here in Step 1, and then runs a second
    grounded search in Step 2 specifically asking Gemini to list and cite the
    web pages returned for that search query.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        timeout: float = STEP1_TIMEOUT_SECONDS,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model_name = model_name
        self.timeout = timeout
        if not self.api_key:
            raise ValueError(
                "Missing GEMINI_API_KEY.\n"
                "  1. Get a key at: https://aistudio.google.com/apikey\n"
                '  2. Export it:    export GEMINI_API_KEY="your-key-here"'
            )

    def run_grounded_search(self, prompt: str) -> models.GroundedSearchTrace:
        """Calls the Gemini generateContent endpoint with google_search grounding."""
        print(
            f"Running Step 1: Asking {self.model_name} (default HIGH thinking, "
            f"timeout={self.timeout:.0f}s)...",
            file=sys.stderr,
        )
        data = _post_gemini_generate_content(
            api_key=self.api_key,
            model_name=self.model_name,
            prompt_text=prompt,
            timeout=self.timeout,
            thinking_level=None,
        )
        trace = parse_gemini_grounding_response(prompt=prompt, data=data)
        if trace.search_queries:
            queries_str = ", ".join(f'"{q}"' for q in trace.search_queries)
            print(f"  -> Step 1 search queries: {queries_str}", file=sys.stderr)
        else:
            print(
                "  -> Step 1 search queries: (none emitted — model answered without searching)",
                file=sys.stderr,
            )
        print(
            f"  -> Step 1 cited/mentioned URLs: {len(trace.cited_urls)} found",
            file=sys.stderr,
        )
        return trace


def parse_gemini_grounding_response(
    prompt: str,
    data: dict,
    resolve_redirects: bool = True,
) -> models.GroundedSearchTrace:
    """Extracts answer, search_queries, and cited_urls from a Gemini API response dict.

    Captures both URLs returned in `groundingMetadata.groundingChunks` (when the
    Google Search tool ran) and any HTTP(S) URLs written directly in the model's
    response text (including when the model answered from training memory without
    invoking search).

    Args:
        prompt: The original user prompt.
        data: Parsed JSON dict from Gemini `generateContent`.
        resolve_redirects: Whether to follow grounding-api-redirect URLs.

    Returns:
        A GroundedSearchTrace populated from `candidates[0]`.
    """
    candidates = data.get("candidates") or []
    if not candidates:
        return models.GroundedSearchTrace(prompt=prompt)

    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts") or []
    answer = "".join(p.get("text", "") for p in parts).strip()

    metadata = (
        candidate.get("groundingMetadata")
        or candidate.get("grounding_metadata")
        or {}
    )
    search_queries = list(
        metadata.get("webSearchQueries")
        or metadata.get("web_search_queries")
        or []
    )

    chunks = (
        metadata.get("groundingChunks")
        or metadata.get("grounding_chunks")
        or []
    )
    supports = (
        metadata.get("groundingSupports")
        or metadata.get("grounding_supports")
        or []
    )

    cited_indices: set[int] = set()
    for support in supports:
        indices = (
            support.get("groundingChunkIndices")
            or support.get("grounding_chunk_indices")
            or []
        )
        cited_indices.update(indices)

    # If the API returned grounding_chunks without explicit support indices,
    # treat all returned grounding_chunks as cited supporting references.
    if not cited_indices and chunks:
        cited_indices = set(range(len(chunks)))

    raw_uris: list[str] = []
    for idx in sorted(cited_indices):
        if 0 <= idx < len(chunks):
            web = chunks[idx].get("web") or {}
            raw_uri = web.get("uri", "")
            if raw_uri:
                raw_uris.append(raw_uri)

    for text_url in extract_urls_from_text(answer):
        if text_url not in raw_uris:
            raw_uris.append(text_url)

    resolved_uris = _resolve_redirect_urls_batch(raw_uris, resolve_redirects)
    cited_urls: list[str] = []
    seen_norms: set[str] = set()
    for final_url in resolved_uris:
        norm = models.normalize_url(final_url)
        if final_url and norm not in seen_norms:
            seen_norms.add(norm)
            cited_urls.append(final_url)

    return models.GroundedSearchTrace(
        prompt=prompt,
        search_queries=search_queries,
        cited_urls=cited_urls,
        answer=answer,
    )


class BaseSearchClient(abc.ABC):
    """Step 2 interface: runs the GenAI's search query to see which URLs show up."""

    @abc.abstractmethod
    def search(
        self, query: str, num_results: int = DEFAULT_SEARCH_RESULTS
    ) -> list[models.SearchResult]:
        """Executes a search query and returns the URLs that showed up.

        Args:
            query: The search query string (from Step 1).
            num_results: Maximum number of results to return.

        Returns:
            A list of SearchResult objects ordered by rank.
        """


class GeminiSearchClient(BaseSearchClient):
    """Live Step 2 client that probes Google Search via Gemini Grounding.

    Because Step 1 only surfaces the URLs Gemini chose to cite when answering
    the user's prompt, Step 2 makes a second Gemini call with `google_search`
    grounding enabled, explicitly asking it to search for the exact query
    `web_search_queries[0]` and list/cite every web page returned. This forces
    `groundingMetadata.groundingChunks` to populate all web results that showed
    up for that query using the same `GEMINI_API_KEY`.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = DEFAULT_SEARCH_MODEL,
        timeout: float = STEP2_TIMEOUT_SECONDS,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model_name = model_name
        self.timeout = timeout
        if not self.api_key:
            raise ValueError(
                "Missing GEMINI_API_KEY.\n"
                "  1. Get a key at: https://aistudio.google.com/apikey\n"
                '  2. Export it:    export GEMINI_API_KEY="your-key-here"'
            )

    def search(
        self, query: str, num_results: int = DEFAULT_SEARCH_RESULTS
    ) -> list[models.SearchResult]:
        """Queries Google Search via Gemini Grounding and extracts returned URLs."""
        print(
            f'Running Step 2: Checking Google Search results for "{query}" '
            f"({self.model_name}, thinkingLevel=LOW, timeout={self.timeout:.0f}s)...",
            file=sys.stderr,
        )
        search_prompt = (
            f'Run a Google search for the exact query: "{query}". '
            f"List the top {num_results} web pages returned for this search "
            "query and cite each result."
        )
        data = _post_gemini_generate_content(
            api_key=self.api_key,
            model_name=self.model_name,
            prompt_text=search_prompt,
            timeout=self.timeout,
            thinking_level="LOW",
        )
        return parse_gemini_search_results(
            data=data,
            num_results=num_results,
            resolve_redirects=True,
        )


def parse_gemini_search_results(
    data: dict,
    num_results: int = DEFAULT_SEARCH_RESULTS,
    resolve_redirects: bool = True,
) -> list[models.SearchResult]:
    """Extracts ranked SearchResult items from a Step 2 Gemini Grounding response.

    Args:
        data: Parsed JSON dict from Gemini `generateContent`.
        num_results: Maximum number of results to return.
        resolve_redirects: Whether to follow grounding-api-redirect URLs.

    Returns:
        A list of deduplicated SearchResult items ordered by appearance.
    """
    candidates = data.get("candidates") or []
    if not candidates:
        return []

    candidate = candidates[0]
    metadata = (
        candidate.get("groundingMetadata")
        or candidate.get("grounding_metadata")
        or {}
    )
    chunks = (
        metadata.get("groundingChunks")
        or metadata.get("grounding_chunks")
        or []
    )

    raw_items: list[tuple[str, str]] = []
    for chunk in chunks:
        web = chunk.get("web") or {}
        raw_uri = web.get("uri", "")
        if raw_uri:
            raw_items.append((raw_uri, web.get("title", "")))

    resolved_uris = _resolve_redirect_urls_batch(
        [uri for uri, _ in raw_items], resolve_redirects
    )

    results: list[models.SearchResult] = []
    seen_normalized: set[str] = set()
    for final_url, (_, title) in zip(resolved_uris, raw_items):
        norm = models.normalize_url(final_url)
        if not norm or norm in seen_normalized:
            continue
        seen_normalized.add(norm)
        results.append(
            models.SearchResult(
                rank=len(results) + 1,
                url=final_url,
                title=title,
            )
        )
        if len(results) >= num_results:
            break

    return results


PRESET_SCENARIOS: dict[str, dict] = {
    "showed_up_and_used": {
        "prompt": "where do I go to start an open source project",
        "target_url": "https://opensource.google/docs/releasing",
        "trace": models.GroundedSearchTrace(
            prompt="where do I go to start an open source project",
            search_queries=["google open source releasing process"],
            cited_urls=["https://opensource.google/docs/releasing"],
            answer=(
                "To start an open source project, visit the Open Source Portal "
                "and complete the 3-step launch checklist."
            ),
        ),
        "search_results": [
            models.SearchResult(
                rank=1,
                url="https://opensource.google/docs/releasing",
                title="Releasing Open Source Projects | Google Open Source",
            ),
        ],
    },
    "showed_up_not_used": {
        "prompt": "how do I make a cloud project",
        "target_url": (
            "https://cloud.google.com/resource-manager/docs/creating-managing-projects"
        ),
        "trace": models.GroundedSearchTrace(
            prompt="how do I make a cloud project",
            search_queries=["google cloud console create project steps"],
            cited_urls=["https://medium.com/devops-daily/easy-gcp-setup-2020"],
            answer=(
                "To create a Google Cloud project, open console.cloud.google.com, "
                "click 'Create Project' in the top bar, name your project, and "
                "click Submit."
            ),
        ),
        "search_results": [
            models.SearchResult(
                rank=1,
                url="https://medium.com/devops-daily/easy-gcp-setup-2020",
                title="Easy Google Cloud Setup in 3 Steps",
            ),
            models.SearchResult(
                rank=2,
                url="https://cloud.google.com/resource-manager/docs/creating-managing-projects",
                title="Creating and Managing Projects | Google Cloud Documentation",
            ),
        ],
    },
    "did_not_show_up": {
        "prompt": "how do I release internal code to github",
        "target_url": "https://opensource.google/docs/releasing",
        "trace": models.GroundedSearchTrace(
            prompt="how do I release internal code to github",
            search_queries=["internal svn git mirror approval form 2018"],
            cited_urls=["https://docs.legacy-system.example/archive/2018-release-handbook"],
            answer=(
                "To release code externally, submit Form 21-A to the review "
                "council with 6 weeks lead time."
            ),
        ),
        "search_results": [
            models.SearchResult(
                rank=1,
                url="https://docs.legacy-system.example/archive/2018-release-handbook",
                title="Legacy Code Release Handbook (Archived)",
            ),
            models.SearchResult(
                rank=2,
                url="https://example.com/svn-export-faq",
                title="SVN to Git Export FAQ",
            ),
        ],
    },
}


class MockGroundedAgentClient(BaseGroundedAgentClient):
    """Simulated Step 1 client for offline testing and demos."""

    def __init__(
        self,
        scenario: str = "showed_up_not_used",
        custom_trace: models.GroundedSearchTrace | None = None,
    ):
        self.scenario = scenario
        self.custom_trace = custom_trace

    def run_grounded_search(self, prompt: str) -> models.GroundedSearchTrace:
        """Returns a simulated GroundedSearchTrace."""
        if self.custom_trace is not None:
            return self.custom_trace
        preset = PRESET_SCENARIOS.get(
            self.scenario, PRESET_SCENARIOS["showed_up_not_used"]
        )
        trace = preset["trace"]
        return models.GroundedSearchTrace(
            prompt=prompt,
            search_queries=list(trace.search_queries),
            cited_urls=list(trace.cited_urls),
            answer=trace.answer,
        )


class MockSearchClient(BaseSearchClient):
    """Simulated Step 2 client for offline testing and demos."""

    def __init__(
        self,
        scenario: str = "showed_up_not_used",
        custom_results: list[models.SearchResult] | None = None,
    ):
        self.scenario = scenario
        self.custom_results = custom_results

    def search(
        self, query: str, num_results: int = DEFAULT_SEARCH_RESULTS
    ) -> list[models.SearchResult]:
        """Returns simulated SearchResult items."""
        if self.custom_results is not None:
            return self.custom_results[:num_results]
        preset = PRESET_SCENARIOS.get(
            self.scenario, PRESET_SCENARIOS["showed_up_not_used"]
        )
        return list(preset["search_results"][:num_results])
