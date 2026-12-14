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
"""Command-line interface for GroundTrace."""

from __future__ import annotations

import argparse
import sys

from groundtrace import audit
from groundtrace import clients

AVAILABLE_SCENARIOS = list(clients.PRESET_SCENARIOS.keys())
REPORT_DIVIDER_WIDTH = 68


def handle_audit(args: argparse.Namespace) -> None:
    """Executes `groundtrace audit` with either live APIs or a mock scenario."""
    if args.live:
        try:
            agent_client: clients.BaseGroundedAgentClient = (
                clients.GeminiGroundingClient(model_name=args.model)
            )
            search_client: clients.BaseSearchClient = (
                clients.GeminiSearchClient()
            )
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            sys.exit(1)
    else:
        agent_client = clients.MockGroundedAgentClient(scenario=args.mock)
        search_client = clients.MockSearchClient(scenario=args.mock)

    try:
        report = audit.run_audit(
            prompt=args.prompt,
            target_url=args.url,
            agent_client=agent_client,
            search_client=search_client,
            top_k=args.top_k,
        )
    except RuntimeError as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
    print(audit.format_report(report))


def handle_demo(args: argparse.Namespace) -> None:
    """Executes `groundtrace demo` across one or all 3 mock buckets."""
    scenarios = (
        AVAILABLE_SCENARIOS if args.scenario == "all" else [args.scenario]
    )
    for idx, name in enumerate(scenarios):
        if idx > 0:
            print("\n" + ("-" * REPORT_DIVIDER_WIDTH) + "\n")
        preset = clients.PRESET_SCENARIOS[name]
        agent_client = clients.MockGroundedAgentClient(scenario=name)
        search_client = clients.MockSearchClient(scenario=name)
        report = audit.run_audit(
            prompt=preset["prompt"],
            target_url=preset["target_url"],
            agent_client=agent_client,
            search_client=search_client,
            top_k=args.top_k,
        )
        print(audit.format_report(report))


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="groundtrace",
        description=(
            "Checks whether your URL shows up and gets used when a search-grounded "
            "GenAI answers a prompt."
        ),
    )
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=audit.DEFAULT_TOP_K,
        help=(
            "Number of top search results to inspect in Step 2 "
            f"(default: {audit.DEFAULT_TOP_K})."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    audit_parser = subparsers.add_parser(
        "audit",
        parents=[common_parser],
        help="Check a single prompt and target URL.",
    )
    audit_parser.add_argument(
        "--prompt",
        "-p",
        "--query",
        "-q",
        dest="prompt",
        required=True,
        help="The natural-language question to ask the GenAI.",
    )
    audit_parser.add_argument(
        "--url",
        "-u",
        "--target",
        "-t",
        dest="url",
        required=True,
        help="Your canonical webpage URL.",
    )
    audit_parser.add_argument(
        "--live",
        action="store_true",
        help="Use the live Gemini API with Google Search Grounding (requires GEMINI_API_KEY).",
    )
    audit_parser.add_argument(
        "--model",
        default=clients.DEFAULT_GEMINI_MODEL,
        help=f"Gemini model to use with --live (default: {clients.DEFAULT_GEMINI_MODEL}).",
    )
    audit_parser.add_argument(
        "--mock",
        choices=AVAILABLE_SCENARIOS,
        default="showed_up_not_used",
        help="Simulated scenario to use when not passing --live.",
    )

    demo_parser = subparsers.add_parser(
        "demo",
        parents=[common_parser],
        help="Run the 3 outcome buckets using simulated traces.",
    )
    demo_parser.add_argument(
        "--scenario",
        "-s",
        choices=["all"] + AVAILABLE_SCENARIOS,
        default="all",
        help="Which simulated bucket to run (default: all).",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args_list = argv if argv is not None else sys.argv[1:]
    if not args_list:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(args_list)
    if args.command == "audit":
        handle_audit(args)
    elif args.command == "demo":
        handle_demo(args)
    else:
        parser.print_help(sys.stderr)
        sys.exit(1)
