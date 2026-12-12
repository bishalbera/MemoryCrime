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
    chat.add_argument(
        "--strategy", choices=["full_context", "stock_compaction"], default="full_context"
    )
    chat.add_argument(
        "--capture-content", action="store_true", help="Save synthetic conversation content locally"
    )
    plan = commands.add_parser("plan", help="Create a reviewable matrix without model calls")
    plan.add_argument("--output", type=Path)
    plan.add_argument("--repetitions", type=int, default=1)
    plan.add_argument("--scenario", action="append")
    plan.add_argument("--strategy", action="append", choices=["full_context", "stock_compaction"])
    plan.add_argument(
        "--summarizer", action="append", choices=["claude-sonnet-4-6", "claude-haiku-4-5-20251001"]
    )
    plan.add_argument("--budget", type=Decimal, default=Decimal("5"))
    plan.add_argument("--threshold", type=int, default=4096)
    plan.add_argument("--target-tokens", type=int, default=8192)
    plan.add_argument("--summary-tokens", type=int, default=512)
    run = commands.add_parser("run", help="Execute a reviewed plan only with explicit --live")
    run.add_argument("plan_file", type=Path)
    run.add_argument("--live", action="store_true")
    run.add_argument("--capture-content", action="store_true")
    commands.add_parser("report").add_argument("experiment_id")
    commands.add_parser("cancel").add_argument("experiment_id")
    args = parser.parse_args(argv)
    if args.command in {"chat", "run"} and not args.live:
        parser.error("Paid execution requires --live; automated tests never make paid calls")
    store = None
    try:
        if args.command == "download":
            print(download(args.destination))
            return 0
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
        if args.command in {"chat", "run"}:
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
            return run_plan(store, args, settings)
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


def run_plan(store, args, settings):
    import sentry_sdk

    from app.experiments.plans import Plan
    from app.experiments.runner import Runner
    from app.observability.tracing import initialize

    proposal = Plan.model_validate_json(args.plan_file.read_text())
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


if __name__ == "__main__":
    raise SystemExit(main())
