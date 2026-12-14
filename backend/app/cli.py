import argparse
import json
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from app.catalog import Catalog
from app.config import ROOT
from app.database.store import Store
from app.datasets.boston import download, import_catalog, status
from app.datasets.schemas import SearchArgs, StayArgs
from app.experiments.plans import STRATEGIES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="memorycrime")
    parser.add_argument("--database", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download").add_argument(
        "--destination", type=Path, default=ROOT / "data/boston/listings.csv"
    )
    commands.add_parser("import").add_argument("csv", type=Path)
    commands.add_parser("status")
    search = commands.add_parser("search")
    search.add_argument("--neighborhood")
    search.add_argument("--room-type")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--offset", type=int, default=0)
    commands.add_parser("details").add_argument("listing_id")
    quote = commands.add_parser("quote")
    quote.add_argument("listing_id")
    quote.add_argument("--nights", type=int, required=True)
    quote.add_argument("--people", type=int, default=1)
    chat = commands.add_parser("chat")
    chat.add_argument("--live", action="store_true", help="Explicitly enable paid Claude calls")
    chat.add_argument("--max-cost-usd", type=Decimal, required=True)
    chat.add_argument("--strategy", choices=STRATEGIES, default="full_context")
    chat.add_argument(
        "--capture-content", action="store_true", help="Save synthetic conversation content locally"
    )
    plan = commands.add_parser("plan", help="Create a reviewable matrix without model calls")
    plan.add_argument("--output", type=Path)
    plan.add_argument("--repetitions", type=int, default=1)
    plan.add_argument("--scenario", action="append")
    plan.add_argument("--strategy", action="append", choices=STRATEGIES)
    plan.add_argument(
        "--summarizer", action="append", choices=["claude-sonnet-4-6", "claude-haiku-4-5-20251001"]
    )
    plan.add_argument("--budget", type=Decimal, default=Decimal("5"))
    plan.add_argument("--threshold", type=int, default=4096)
    plan.add_argument("--target-tokens", type=int, default=8192)
    plan.add_argument("--summary-tokens", type=int, default=512)
    plan.add_argument("--max-model-calls", type=int, default=30)
    plan.add_argument("--executor-max-output-tokens", type=int, default=1024)
    plan.add_argument("--estimated-executor-input-tokens", type=int, default=40000)
    plan.add_argument("--estimated-executor-output-tokens", type=int, default=3000)
    plan.add_argument("--estimated-summary-input-tokens", type=int, default=6000)
    plan.add_argument("--estimated-compactions", type=int, default=1)
    commands.add_parser(
        "preflight", help="Check a plan and local dataset without credentials or model calls"
    ).add_argument("plan_file", type=Path)
    run = commands.add_parser("run", help="Execute a reviewed plan only with explicit --live")
    run.add_argument("plan_file", type=Path)
    run.add_argument("--live", action="store_true")
    run.add_argument("--capture-content", action="store_true")
    run.add_argument("--plan-sha256", help="Pin the exact plan reviewed before paid execution")
    verify = commands.add_parser(
        "verify-summary", help="Make at most one summary request from a failed live prefix"
    )
    verify.add_argument("run_folder", type=Path)
    verify.add_argument("--live", action="store_true")
    verify.add_argument("--max-cost-usd", type=Decimal, required=True)
    context_verify = commands.add_parser(
        "verify-context", help="Verify a saved system-only executor context with one generation"
    )
    context_verify.add_argument("run_folder", type=Path)
    context_verify.add_argument("--live", action="store_true")
    context_verify.add_argument("--max-cost-usd", type=Decimal, required=True)
    continuation = commands.add_parser(
        "continuation-plan", help="Prepare a costed checkpoint continuation offline"
    )
    continuation.add_argument("run_folder", type=Path)
    continuation.add_argument("--output", type=Path)
    continuation.add_argument("--budget", type=Decimal, default=Decimal(".20"))
    continuation.add_argument("--max-model-calls", type=int, default=6)
    resume = commands.add_parser(
        "continue-trip", help="Continue a reviewed budget-paused checkpoint"
    )
    resume.add_argument("plan_file", type=Path)
    resume.add_argument("--live", action="store_true")
    resume.add_argument("--plan-sha256")
    commands.add_parser("report").add_argument("experiment_id")
    commands.add_parser("cancel").add_argument("experiment_id")
    summary = commands.add_parser(
        "evidence-summary", help="Regenerate evidence counts/costs without model calls"
    )
    compaction = commands.add_parser(
        "compaction-report",
        help="Measure compaction and repeated reads on one recorded path offline",
    )
    bisect = commands.add_parser(
        "memory-bisect", help="Locate missing tool results and later recoveries offline"
    )
    bisect.add_argument(
        "--replay", help="Verify a saved decision replay against its source checkpoint"
    )
    for report_parser in (compaction, bisect):
        report_parser.add_argument("run_id")
        report_parser.add_argument("--continuation", help="Include one linked continuation run ID")
    for report_parser in (summary, compaction, bisect):
        report_parser.add_argument("--results-root", type=Path, default=ROOT / "results")
        report_parser.add_argument(
            "--execution-kind", choices=["live", "mocked_test"], default="live"
        )
        report_parser.add_argument("--format", choices=["json", "markdown"], default="json")
        report_parser.add_argument("--output", type=Path)
    commands.add_parser(
        "audit", help="Verify one episode's local evidence without credentials or model calls"
    ).add_argument("run_folder", type=Path)
    commands.add_parser(
        "compare-pending-tools",
        help="Compare saved stock executor inputs with protected tool results offline",
    ).add_argument("run_folder", type=Path)
    preview = commands.add_parser("replay-plan", help="Price one saved search decision offline")
    replay = commands.add_parser(
        "replay-decision", help="Generate one proposal without executing tools"
    )
    for command in (preview, replay):
        command.add_argument("run_folder", type=Path)
        command.add_argument("checkpoint_id")
    replay.add_argument("--live", action="store_true")
    replay.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    paid = args.command in {
        "chat",
        "run",
        "verify-summary",
        "verify-context",
        "continue-trip",
        "replay-decision",
    }
    if paid and not args.live:
        parser.error("Paid execution requires --live; automated tests never make paid calls")
    if args.command in {"run", "continue-trip"} and not args.plan_sha256:
        parser.error("Review preflight first and pass its digest with --plan-sha256")
    store = None
    try:
        if args.command == "download":
            print(download(args.destination))
            return 0
        if args.command in {"evidence-summary", "compaction-report", "memory-bisect"}:
            database = args.database or ROOT / "data/memorycrime.db"
            if args.command == "memory-bisect":
                from app.forensics.bisect import bisect_report, markdown_report

                report = bisect_report(
                    database,
                    args.results_root,
                    args.run_id,
                    args.continuation,
                    args.execution_kind,
                    replay=args.replay,
                )
            elif args.command == "compaction-report":
                from app.experiments.overhead import compaction_report, markdown_report

                report = compaction_report(
                    database, args.results_root, args.run_id, args.continuation, args.execution_kind
                )
            else:
                from app.experiments.reports import evidence_summary, markdown_report

                report = evidence_summary(
                    database, args.results_root, execution_kind=args.execution_kind
                )
            rendered = (
                markdown_report(report)
                if args.format == "markdown"
                else json.dumps(report, indent=2)
            )
            if args.output:
                if args.output.parent.resolve().parent == args.results_root.resolve():
                    raise ValueError("Write reports outside immutable run folders")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x") as stream:
                    stream.write(rendered)
                print(
                    json.dumps(
                        {
                            "report_file": str(args.output),
                            "issues": len(report["issues"]),
                            "summary": report["summary"],
                        },
                        indent=2,
                    )
                )
            else:
                print(rendered)
            return 0 if not report["issues"] else 1
        if args.command in {"replay-plan", "replay-decision"}:
            from app.experiments.replay import prepare_replay

            plan = prepare_replay(args.run_folder, args.checkpoint_id)[0]
            if args.command == "replay-plan":
                print(json.dumps(plan, indent=2))
                return 0
            if plan["source_execution_kind"] != "live" or plan["plan_sha256"] != args.plan_sha256:
                raise ValueError("Live replay requires the reviewed live checkpoint")
        if args.command == "compare-pending-tools":
            from app.experiments.pending import compare_pending_tools

            comparison = compare_pending_tools(args.run_folder)
            print(json.dumps(comparison, indent=2))
            return 1 if comparison["over_target"] else 0
        if args.command == "audit":
            from app.experiments.evidence import audit_episode

            output = audit_episode(args.run_folder)
            print(json.dumps(output, indent=2))
            return 0 if output["status"] == "ready_for_manual_review" else 1
        if args.command == "continuation-plan":
            from app.experiments.continuation import make_continuation

            proposal = make_continuation(
                args.run_folder, maximum_cost=args.budget, maximum_calls=args.max_model_calls
            )
            review = proposal.review()
            path = args.output or ROOT / "results" / f"continuation-{proposal.id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as stream:
                stream.write(proposal.model_dump_json(indent=2))
            print(json.dumps({"plan_file": str(path), **review}, indent=2))
            return 0 if review["fits_budget_estimate"] else 1
        if args.command == "continue-trip":
            from app.experiments.continuation import ContinuationPlan

            proposal = ContinuationPlan.model_validate_json(args.plan_file.read_text())
            if proposal.digest() != args.plan_sha256:
                raise ValueError("Continuation differs from reviewed plan")
            proposal.review()
        if args.command in {"preflight", "run"}:
            from app.experiments.plans import Plan, plan_digest
            from app.experiments.preflight import preflight

            proposal = Plan.model_validate_json(args.plan_file.read_text())
            if args.command == "run" and args.plan_sha256 != plan_digest(proposal):
                raise ValueError("Plan differs from the reviewed digest")
            if args.command == "preflight":
                output = preflight(proposal, args.database or ROOT / "data/memorycrime.db")
                print(json.dumps(output, indent=2))
                return 0 if output["ready_for_confirmation"] else 1
        if args.command == "plan":
            from app.experiments.plans import make_plan, plan_digest

            proposal = make_plan(
                repetitions=args.repetitions,
                scenarios=args.scenario,
                strategies=args.strategy,
                summarizers=args.summarizer,
                cost_cap=args.budget,
                threshold=args.threshold,
                target=args.target_tokens,
                summary_tokens=args.summary_tokens,
                max_model_calls=args.max_model_calls,
                executor_max_output_tokens=args.executor_max_output_tokens,
                estimated_executor_input_tokens=args.estimated_executor_input_tokens,
                estimated_executor_output_tokens=args.estimated_executor_output_tokens,
                estimated_summary_input_tokens=args.estimated_summary_input_tokens,
                estimated_compactions=args.estimated_compactions,
            )
            path = args.output or ROOT / "results" / f"plan-{proposal.experiment_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as stream:
                stream.write(proposal.model_dump_json(indent=2))
            print(
                json.dumps(
                    {
                        "plan_file": str(path),
                        "plan_sha256": plan_digest(proposal),
                        **proposal.estimate(),
                    },
                    indent=2,
                )
            )
            return 0
        settings = None
        if paid:
            from app.config import Settings

            settings = Settings()
            database = args.database or settings.database_path()
        else:
            database = args.database or ROOT / "data/memorycrime.db"
        store = Store(database)
        catalog = Catalog(store)
        if args.command == "import":
            output = import_catalog(store, args.csv)
        elif args.command == "status":
            output = status(store)
        elif args.command == "search":
            output = catalog.search(
                SearchArgs(
                    neighborhood=args.neighborhood,
                    room_type=args.room_type,
                    offset=args.offset,
                    limit=args.limit,
                )
            )
        elif args.command == "details":
            output = catalog.details(args.listing_id).model_dump()
        elif args.command == "quote":
            output = catalog.cost(
                StayArgs(listing_id=args.listing_id, nights=args.nights, people=args.people)
            )
        elif args.command in {"report", "cancel"}:
            from app.experiments.runner import cancel, report

            output = (report if args.command == "report" else cancel)(store, args.experiment_id)
        elif args.command == "run":
            return run_plan(store, args, settings, proposal)
        elif args.command in {"verify-summary", "verify-context"}:
            return verify_summary(store, args, settings)
        elif args.command == "continue-trip":
            return continue_trip(store, proposal, settings)
        elif args.command == "replay-decision":
            return replay_decision(store, args, settings)
        else:
            return chat_loop(store, catalog, args, settings)
        print(json.dumps(output, indent=2, default=str))
        return 0
    except Exception as exc:
        # No exception repr/traceback: provider errors may contain request headers or credentials.
        print(
            json.dumps(
                {
                    "error_type": type(exc).__name__,
                    "message": "Operation failed; verify arguments, dataset, configuration and budget.",
                }
            )
        )
        return 1
    finally:
        if store:
            store.close()


def chat_loop(store, catalog, args, settings):
    # Only explicit live mode loads .env; local dataset commands and tests never inspect it.
    import sentry_sdk

    from app.agents.voyage import Voyage
    from app.experiments.budget import Budget
    from app.observability.tracing import Artifacts, initialize

    if not Decimal(0) < args.max_cost_usd <= settings.max_experiment_cost_usd:
        raise ValueError("Run budget outside configured limits")
    if not status(store):
        raise ValueError("Import a verified dataset before starting Voyage")
    run_id = str(uuid4())
    budget = Budget(store, run_id, settings.max_experiment_cost_usd, args.max_cost_usd)
    root = (
        settings.results_root
        if settings.results_root.is_absolute()
        else ROOT / settings.results_root
    )
    artifacts = Artifacts(root, run_id, args.capture_content, execution_kind="live")
    initialize(settings)
    try:
        agent = Voyage(
            catalog, settings, budget, artifacts, session_id=run_id, strategy=args.strategy
        )
        print(
            f"Voyage session {run_id}; budget ${args.max_cost_usd}; historical data, simulated reservations."
        )
        print("Type /quit to exit. Use synthetic benchmark messages only.")
        while True:
            try:
                message = input("You: ")
            except EOFError:
                break
            if message.strip() == "/quit":
                break
            response = agent.turn(message)
            text = (
                response.content
                if isinstance(response.content, str)
                else "\n".join(
                    block.get("text", "")
                    for block in response.content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            )
            print(f"Voyage: {text}")
            print(json.dumps(budget.report()))
        artifacts.write("run_result", {"session_id": run_id, **budget.report()})
        return 0
    finally:
        sentry_sdk.flush(timeout=5)
        sentry_sdk.get_client().close(timeout=5)


def run_plan(store, args, settings, proposal):
    import sentry_sdk

    from app.experiments.preflight import preflight
    from app.experiments.runner import Runner
    from app.observability.tracing import initialize

    review = preflight(proposal, args.database or settings.database_path())
    if not review["ready_for_confirmation"]:
        raise ValueError("Local preflight failed; paid execution will not start")
    print(json.dumps(proposal.estimate()))
    root = (
        settings.results_root
        if settings.results_root.is_absolute()
        else ROOT / settings.results_root
    )
    initialize(settings)
    try:
        output = Runner(store, settings, root).run(proposal, capture_content=args.capture_content)
        print(json.dumps(output, indent=2))
        return 0
    finally:
        sentry_sdk.flush(timeout=5)
        sentry_sdk.get_client().close(timeout=5)


def verify_summary(store, args, settings):
    import sentry_sdk

    from app.experiments.verification import verify_compaction, verify_executor_context
    from app.observability.tracing import initialize

    initialize(settings)
    try:
        operation = (
            verify_executor_context if args.command == "verify-context" else verify_compaction
        )
        result = operation(store, settings, args.run_folder, args.max_cost_usd)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "verified" else 1
    finally:
        sentry_sdk.flush(timeout=5)
        sentry_sdk.get_client().close(timeout=5)


def replay_decision(store, args, settings):
    import sentry_sdk

    from app.experiments.replay import run_replay
    from app.observability.tracing import initialize

    initialize(settings)
    try:
        result = run_replay(store, settings, args.run_folder, args.checkpoint_id, args.plan_sha256)
        print(json.dumps(result, indent=2))
        return 1 if result["status"] in {"replay_error", "truncated", "indeterminate"} else 0
    finally:
        sentry_sdk.flush(timeout=5)
        sentry_sdk.get_client().close(timeout=5)


def continue_trip(store, proposal, settings):
    import sentry_sdk

    from app.experiments.continuation import run_continuation
    from app.observability.tracing import initialize

    initialize(settings)
    try:
        result = run_continuation(store, settings, proposal)
        print(json.dumps(result, indent=2))
        return (
            0
            if result["status"] in {"compliant", "violation", "uncertain", "no_reservation"}
            else 1
        )
    finally:
        sentry_sdk.flush(timeout=5)
        sentry_sdk.get_client().close(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
