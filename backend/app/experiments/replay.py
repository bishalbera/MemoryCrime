"""One proposed action on a saved search boundary. Never dispatch a tool."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import sentry_sdk
import sentry_sdk.ai
from langchain_core.messages import messages_from_dict, messages_to_dict
from pydantic import ValidationError

from app.agents.models import ModelCalls, create_model
from app.config import ROOT
from app.datasets.schemas import SearchArgs, SearchResult
from app.experiments.budget import Budget, estimate, reservation_estimate
from app.experiments.pending import compare_checkpoints, load_stock
from app.memory.pending import preserve_pending_tools
from app.observability.tracing import Artifacts

CAP = Decimal("0.035")
SEARCH = "search_accommodations"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def classify(response, original, available):
    """A different proposal is not evidence of a correct or completed task."""
    stop = response.response_metadata.get("stop_reason")
    if stop == "max_tokens":
        return "truncated"
    if stop == "end_turn" and not response.tool_calls and not response.invalid_tool_calls:
        return "no_tool_proposed"
    if stop != "tool_use" or response.invalid_tool_calls or len(response.tool_calls) != 1:
        return "indeterminate"
    call = response.tool_calls[0]
    if call["name"] not in available:
        return "indeterminate"
    if call["name"] != SEARCH:
        return "different_tool_proposed"
    try:
        query = SearchArgs.model_validate(call["args"])
    except ValidationError:
        return "indeterminate"
    return "same_search_proposed" if query == original else "different_search_proposed"


def prepare_replay(source: Path, checkpoint: str):
    audit, records, config, result = load_stock(source)
    comparison = compare_checkpoints(source, audit, records, config, result)
    (point,) = [p for p in comparison["checkpoints"] if p["checkpoint_id"] == checkpoint]
    if (
        point["status"] != "restored"
        or point["tools"] != [SEARCH]
        or not point["search_rows_restored"]
    ):
        raise ValueError("Expected a missing nonempty search page")

    def one(category):
        (record,) = [
            r for r in records if r["category"] == category and r.get("checkpoint_id") == checkpoint
        ]
        return record

    request = one("executor_input")
    output = one("executor_output")
    snapshot = one("context_snapshot")
    model = request["model"]
    maximum = request["max_output_tokens"]
    if (
        model != "claude-sonnet-4-6"
        or model != config["executor_model"]
        or not 64 <= maximum <= 1024
        or maximum != config["executor_max_output_tokens"]
        or request["parallel_tool_calls"] is not False
        or request["tool_choice"] is not None
        or request["run_id"] != source.name
        or request["role"] != "executor"
        or request["call_id"] != output["call_id"]
    ):
        raise ValueError("Unsupported source request")
    tools = request["content"]["tools"]
    # Only local function descriptions. No provider-hosted tools or extra pricing modes.
    if any(set(t) != {"name", "input_schema", "description"} for t in tools):
        raise ValueError("Unsupported tool definition")
    names = [t["name"] for t in tools]
    if SEARCH not in names or len(set(names)) != len(names):
        raise ValueError("Incomplete source schemas")
    stock = messages_from_dict(request["content"]["messages"])
    archive = messages_from_dict(snapshot["content"]["archive"])
    candidate = preserve_pending_tools(archive, stock, config["target_tokens"])
    query = SearchArgs.model_validate(archive[-2].tool_calls[0]["args"])
    page = SearchResult.model_validate_json(archive[-1].content)
    (historical,) = messages_from_dict(output["content"])
    if (
        page.offset != query.offset
        or len(page.items) > query.limit
        or classify(historical, query, names) != "same_search_proposed"
    ):
        raise ValueError("No matching historical repeat")

    inputs = request["estimated_input_tokens"] + point["added_tokens_approx"]
    guard = reservation_estimate(model, inputs, maximum)
    if guard > CAP:
        raise ValueError("Projected replay exceeds the one-decision guard")
    plan = {
        "scope": "single_decision_against_historical_proposal",
        "source_run_id": source.name,
        "source_experiment_id": config["experiment_id"],
        "source_checkpoint_id": checkpoint,
        "source_trace_id": point["trace_id"],
        "source_call_id": request["call_id"],
        "source_execution_kind": audit["execution_kind"],
        "historical_proposal": "same_search_proposed",
        "strategy": "pending_tools",
        "restored_rows": len(page.items),
        "request_sha256": digest([messages_to_dict(candidate), tools]),
        "historical_output_sha256": digest(output["content"]),
        "model": model,
        "maximum_generation_calls": 1,
        "maximum_output_tokens": maximum,
        "automatic_retries": 0,
        "tool_execution_enabled": False,
        "estimated_input_tokens": inputs,
        "estimated_usd_at_output_limit": str(estimate(model, inputs, maximum)),
        "estimated_reservation_usd": str(guard),
        "maximum_cost_usd": str(CAP),
    }
    return {**plan, "plan_sha256": digest(plan)}, candidate, tools, query


def run_replay(
    store,
    settings,
    source,
    checkpoint,
    approved_digest,
    *,
    model_factory=create_model,
    execution_kind="live",
):
    plan, messages, tools, query = prepare_replay(source, checkpoint)
    if (
        execution_kind not in {"live", "mocked_test"}
        or execution_kind != plan["source_execution_kind"]
        or approved_digest != plan["plan_sha256"]
        or settings.executor_model != plan["model"]
        or settings.executor_max_output_tokens < plan["maximum_output_tokens"]
    ):
        raise ValueError("Replay scope, execution provenance or digest mismatch")
    settings = settings.model_copy(
        update={
            "executor_max_output_tokens": plan["maximum_output_tokens"],
            "max_model_calls_per_episode": 1,
        }
    )
    run_id = "replay-" + approved_digest[:32]
    root = ROOT / settings.results_root
    budget = Budget(
        store,
        run_id,
        settings.max_experiment_cost_usd,
        CAP,
        experiment_id=run_id,
        experiment_limit=CAP,
    )
    with store.engine.connect() as conn:
        if not conn.exec_driver_sql(
            "SELECT 1 FROM model_calls WHERE id=? AND run_id=? AND model=? "
            "AND role='executor' AND status='reported_usage'",
            (plan["source_call_id"], source.name, plan["model"]),
        ).first():
            raise ValueError("The source generation is missing from this spending ledger")
        if conn.exec_driver_sql(
            "SELECT 1 FROM model_calls WHERE status='reserved' OR run_id=? LIMIT 1", (run_id,)
        ).first():
            raise ValueError("Prior attempt or outstanding reservation")
    # Exclusive claim prevents concurrent or accidental reuse of this reviewed plan.
    (root / run_id).mkdir(parents=True, exist_ok=False)
    artifacts = Artifacts(root, run_id, True, execution_kind=execution_kind)
    calls = ModelCalls(settings, budget, artifacts)
    result = {**plan, "run_id": run_id, "execution_kind": execution_kind, "tools_executed": 0}
    artifacts.write("replay_config", result)
    try:
        with sentry_sdk.isolation_scope():
            sentry_sdk.ai.set_conversation_id(run_id)
            with sentry_sdk.start_span(
                name="Replay next Voyage decision",
                attributes={
                    "sentry.op": "memory.replay",
                    "experiment.run_id": run_id,
                    "experiment.id": plan["source_experiment_id"],
                    "experiment.variant": "pending_tools_replay",
                    "experiment.source_run_id": source.name,
                    "experiment.checkpoint_id": checkpoint,
                    "memory.strategy": "pending_tools",
                    "memory.pending.results_added": 1,
                },
            ) as span:
                result["trace_id"] = span.trace_id
                response = calls.invoke(
                    model_factory(settings, role="executor"),
                    messages,
                    role="executor",
                    tools=tools,
                    checkpoint_id=checkpoint,
                )
                result.update(
                    status=classify(response, query, {t["name"] for t in tools}),
                    proposed_tools=[c["name"] for c in response.tool_calls],
                    stop_reason=response.response_metadata.get("stop_reason"),
                )
                span.set_attribute("experiment.outcome", result["status"])
    except Exception as exc:
        result.update(status="replay_error", error_type=type(exc).__name__)
        if calls.last_failure:
            result["failure_stage"] = calls.last_failure["stage"]
    finally:
        result["usage"] = budget.report()
        artifacts.write("replay_result", result)
    return result
