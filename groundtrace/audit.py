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
"""Core 2-step audit execution and plain-English report formatting."""

from __future__ import annotations

from groundtrace import clients
from groundtrace import models

DEFAULT_TOP_K = 5


def run_audit(
    prompt: str,
    target_url: str,
    agent_client: clients.BaseGroundedAgentClient,
    search_client: clients.BaseSearchClient,
    top_k: int = DEFAULT_TOP_K,
) -> models.AuditReport:
    """Runs the 2-step grounded search audit and classifies into 1 of 3 buckets.

    Step 1: Run `prompt` through the grounded GenAI client to get the search
        query it generated and the URLs it cited.
    Step 2: Run the GenAI's generated search query through the search client to
        see which URLs showed up for that query.

    Args:
        prompt: The natural-language user question to test.
        target_url: The canonical documentation URL to check for.
        agent_client: Step 1 grounded GenAI client.
        search_client: Step 2 search client.
        top_k: Maximum search results to inspect in Step 2 (default: 5).

    Returns:
        An AuditReport with the 3-bucket outcome.
    """
    # Step 1: Run Gemini Grounded Search
    trace = agent_client.run_grounded_search(prompt)

    # Step 2: Use the search query emitted by Step 1 (or fallback to prompt)
    executed_query = trace.search_queries[0] if trace.search_queries else prompt
    search_results = search_client.search(
        query=executed_query,
        num_results=top_k,
    )[:top_k]

    norm_targets = {models.normalize_url(target_url)}
    if isinstance(agent_client, clients.GeminiGroundingClient):
        resolved_target = clients.resolve_redirect_url(target_url, force=True)
        norm_targets.add(models.normalize_url(resolved_target))

    norm_cited = {models.normalize_url(u) for u in trace.cited_urls}

    target_result: models.SearchResult | None = None
    for result in search_results:
        if result.normalized_url in norm_targets and target_result is None:
            target_result = result

    was_used = bool(norm_targets & norm_cited)

    # Classify into one of the 3 buckets
    if was_used:
        outcome = models.AuditOutcome.SHOWED_UP_AND_USED
    elif target_result is not None:
        outcome = models.AuditOutcome.SHOWED_UP_NOT_USED
    else:
        outcome = models.AuditOutcome.DID_NOT_SHOW_UP

    return models.AuditReport(
        prompt=prompt,
        target_url=target_url,
        outcome=outcome,
        trace=trace,
        executed_search_query=executed_query,
        search_results=search_results,
        target_result=target_result,
    )


def format_report(report: models.AuditReport) -> str:
    """Formats an AuditReport into a plain-English terminal summary.

    Args:
        report: The completed AuditReport to format.

    Returns:
        A plain-text multi-line report string.
    """
    lines: list[str] = []
    lines.append(f"Prompt: {report.prompt}")
    lines.append(f"Target URL: {report.target_url}")
    lines.append("")

    # Step 1 summary
    lines.append("Step 1: Gemini Grounded Search")
    if report.trace.search_queries:
        queries_str = ", ".join(f'"{q}"' for q in report.trace.search_queries)
        lines.append(f"  Search query GenAI used: {queries_str}")
    else:
        lines.append("  Search query GenAI used: (none emitted; used prompt)")

    if report.trace.cited_urls:
        lines.append("  URLs GenAI used:")
        for url in report.trace.cited_urls:
            lines.append(f"    - {url}")
    else:
        lines.append("  URLs GenAI used: (none)")

    if report.trace.answer:
        lines.append("  GenAI response:")
        for ans_line in report.trace.answer.splitlines():
            lines.append(f"    {ans_line}")
    lines.append("")

    # Step 2 summary
    lines.append(
        f'Step 2: Search Results for "{report.executed_search_query}"'
    )
    if report.search_results:
        for res in report.search_results:
            is_target = (
                res.normalized_url == report.normalized_target_url
                or (
                    report.target_result is not None
                    and res.rank == report.target_result.rank
                )
            )
            marker = "  <-- YOUR URL" if is_target else ""
            title_part = f" ({res.title})" if res.title else ""
            lines.append(f"  #{res.rank} {res.url}{title_part}{marker}")
    else:
        lines.append("  (no search results returned)")
    lines.append("")

    # 3-Bucket Verdict
    lines.append(f"Outcome: {report.outcome.value}")
    if report.outcome == models.AuditOutcome.SHOWED_UP_AND_USED:
        if report.target_result:
            lines.append(
                f"Your URL showed up in the search (rank #{report.target_result.rank}) "
                "and the GenAI used it."
            )
        else:
            lines.append("Your URL showed up in the search and the GenAI used it.")

    elif report.outcome == models.AuditOutcome.SHOWED_UP_NOT_USED:
        rank = report.target_result.rank if report.target_result else "?"
        lines.append(
            f"Your URL showed up in the search (rank #{rank}) and the GenAI "
            "didn't use it."
        )
        if report.trace.cited_urls:
            lines.append("")
            lines.append("What the GenAI used instead:")
            for url in report.trace.cited_urls:
                lines.append(f"  - {url}")

    else:
        lines.append(
            "Your URL did not show up in the search when the GenAI searched "
            f'"{report.executed_search_query}".'
        )

    return "\n".join(lines)
