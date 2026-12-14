import json
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import sentry_sdk
import sentry_sdk.ai
from langchain_core.messages import SystemMessage, messages_from_dict, messages_to_dict

from app.agents.context import executor_context
from app.agents.models import ModelCalls, create_model
from app.config import ROOT
from app.experiments.budget import Budget
from app.experiments.evidence import audit_episode
from app.memory.strategies import StockCompaction
from app.observability.tracing import Artifacts


def load_prefix(folder: Path):
    audit = audit_episode(folder)
    if any(i["code"] != "episode_incomplete" for i in audit["issues"]):
        raise ValueError("Source evidence has missing files or inconsistent links")
    records = [json.loads(p.read_bytes()) for p in folder.glob("*.json")]

    def one(category):
        found = [r for r in records if r["category"] == category]
        if len(found) != 1:
            raise ValueError("Ambiguous source episode")
        return found[0]

    result, config = one("episode_result"), one("run_config")
    if result.get("status") != "execution_error" or result.get("compactions") != 0:
        raise ValueError("Verification supports only a failure before the first compaction")
    if config.get("strategy") != "stock_compaction":
        raise ValueError("Source must use stock compaction")
    if not audit["checkpoints"]:
        raise ValueError("No source checkpoint")
    last = audit["checkpoints"][-1]
    snapshot = next(
        r
        for r in records
        if r.get("checkpoint_id") == last["checkpoint_id"] and r["category"] == "context_snapshot"
    )
    response = next(
        r
        for r in records
        if r.get("call_id") == last["executor_call_id"] and r["category"] == "executor_output"
    )
    request = next(
        r
        for r in records
        if r.get("call_id") == last["executor_call_id"] and r["category"] == "executor_input"
    )
    schemas = request["content"].get("tools")
    if (
        not isinstance(schemas, list)
        or not schemas
        or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in schemas)
    ):
        raise ValueError("Source tool schemas are missing")
    tool = next(
        (
            r
            for r in records
            if r.get("executor_call_id") == last["executor_call_id"]
            and r["category"] == "tool_execution"
        ),
        None,
    )
    if not response["content"][0]["data"].get("tool_calls") or not tool:
        raise ValueError("The failed working context cannot be reconstructed from these artifacts")
    # A new model request uses the genuine saved prefix; no user constraint is edited.
    messages = messages_from_dict(
        snapshot["content"]["archive"] + response["content"] + tool["content"]
    )
    return messages, schemas, config, audit["execution_kind"]


def verify_compaction(
    store,
    settings,
    source: Path,
    maximum_cost: Decimal,
    *,
    model_factory=create_model,
    execution_kind="live",
):
    if not maximum_cost.is_finite() or not Decimal(0) < maximum_cost <= min(
        Decimal(".05"), settings.max_experiment_cost_usd
    ):
        raise ValueError("Summary verification budget must be at most $0.05")
    if execution_kind not in {"live", "mocked_test"}:
        raise ValueError("Unknown execution provenance")
    messages, schemas, config, source_kind = load_prefix(source)
    if execution_kind == "live" and source_kind != "live":
        raise ValueError("Live verification requires an actual live source")
    settings = settings.model_copy(
        update={
            "summarizer_model": config["summarizer_model"],
            "compaction_threshold": config["threshold"],
            "context_target_tokens": config["target_tokens"],
            "summary_token_budget": min(
                config["summary_tokens"], settings.summary_token_budget, 512
            ),
            "max_model_calls_per_episode": 1,
        }
    )
    run_id = str(uuid4())
    root = (
        settings.results_root
        if settings.results_root.is_absolute()
        else ROOT / settings.results_root
    )
    artifacts = Artifacts(root, run_id, True, execution_kind=execution_kind)
    budget = Budget(store, run_id, settings.max_experiment_cost_usd, maximum_cost)
    calls = ModelCalls(settings, budget, artifacts)
    result = {
        "run_id": run_id,
        "source_run_id": source.name,
        "source_experiment_id": config["experiment_id"],
        "execution_kind": execution_kind,
        "scope": "saved_prefix_summary_verification; not an independent episode or causal intervention",
        "summarizer_model": settings.summarizer_model,
        "maximum_cost_usd": str(maximum_cost),
        "maximum_generation_calls": 1,
        "maximum_output_tokens": settings.summary_token_budget,
        "automatic_retries": 0,
        "artifact_folder": str(artifacts.folder),
        "source_provenance": source_kind,
        "prefix_capture": "reconstructed_after_last_captured_tool_result",
    }
    artifacts.write("verification_config", result)
    try:
        with sentry_sdk.isolation_scope():
            sentry_sdk.ai.set_conversation_id(run_id)
            with sentry_sdk.start_span(
                name="Verify compaction request",
                attributes={"sentry.op": "memory.verify", "experiment.source_run_id": source.name},
            ) as span:
                result["trace_id"] = span.trace_id
                model = model_factory(settings, role="summarizer")
                memory = StockCompaction(settings, model, calls, artifacts, tools=schemas)
                memory.prepare(messages)
                result["compactions"] = memory.compactions
                result["status"] = "verified" if memory.compactions == 1 else "not_triggered"
                result["summary_stop_reason"] = (
                    memory.events[0]["summary_stop_reason"] if memory.events else None
                )
                if result["summary_stop_reason"] == "max_tokens":
                    result["status"] = "request_accepted_summary_truncated"
    except Exception as error:
        result.update(status="verification_error", error_type=type(error).__name__)
        if calls.last_failure:
            result["failure"] = {
                k: calls.last_failure[k]
                for k in (
                    "stage",
                    "http_status",
                    "provider_message_sanitized",
                    "missing_tool_call_ids",
                    "unexpected_tool_result_ids",
                )
                if k in calls.last_failure
            }
    finally:
        result["usage"] = budget.report()
        artifacts.write("verification_result", result)
    return result


def verify_executor_context(
    store,
    settings,
    source: Path,
    maximum_cost: Decimal,
    *,
    model_factory=create_model,
    execution_kind="live",
):
    """One generation checks the provider bridge; proposed tools are never executed."""
    if not maximum_cost.is_finite() or not Decimal(0) < maximum_cost <= min(
        Decimal(".03"), settings.max_experiment_cost_usd
    ):
        raise ValueError("Executor verification budget must be at most $0.03")
    if execution_kind not in {"live", "mocked_test"}:
        raise ValueError("Unknown execution provenance")
    audit = audit_episode(source)
    allowed = {
        "episode_incomplete",
        "model_call_failure_recorded",
        "checkpoint_executor_link_missing",
    }
    if any(i["code"] not in allowed for i in audit["issues"]) or not audit["checkpoints"]:
        raise ValueError("Source evidence integrity failed")
    if execution_kind == "live" and audit["execution_kind"] != "live":
        raise ValueError("Live verification requires a live source")
    checkpoint_id = audit["checkpoints"][-1]["checkpoint_id"]
    records = [json.loads(p.read_bytes()) for p in source.glob("*.json")]
    preparations = [
        r
        for r in records
        if r["category"] == "model_preparation"
        and r.get("checkpoint_id") == checkpoint_id
        and r.get("role") == "executor"
    ]
    if len(preparations) != 1:
        raise ValueError("Expected exactly one captured executor preparation")
    preparation = preparations[0]
    snapshot = next(
        r
        for r in records
        if r["category"] == "context_snapshot" and r.get("checkpoint_id") == checkpoint_id
    )
    if snapshot["content"]["effective_messages"] != preparation["content"]["messages"]:
        raise ValueError("Captured preparation does not match its source checkpoint")
    framework = messages_from_dict(preparation["content"]["messages"])
    schemas = preparation["content"].get("tools")
    if (
        not framework
        or not all(isinstance(m, SystemMessage) for m in framework)
        or not isinstance(schemas, list)
        or not schemas
        or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in schemas)
    ):
        raise ValueError("Verification requires a system-only source and tool schemas")
    messages, continuation_id = executor_context(framework)
    settings = settings.model_copy(
        update={
            "executor_model": preparation["model"],
            "executor_max_output_tokens": min(settings.executor_max_output_tokens, 512),
            "max_model_calls_per_episode": 1,
        }
    )
    run_id = str(uuid4())
    root = (
        settings.results_root
        if settings.results_root.is_absolute()
        else ROOT / settings.results_root
    )
    artifacts = Artifacts(root, run_id, True, execution_kind=execution_kind)
    budget = Budget(store, run_id, settings.max_experiment_cost_usd, maximum_cost)
    calls = ModelCalls(settings, budget, artifacts)
    result = {
        "run_id": run_id,
        "source_run_id": source.name,
        "source_checkpoint_id": checkpoint_id,
        "source_provenance": audit["execution_kind"],
        "execution_kind": execution_kind,
        "scope": "saved_context_executor_verification; not a completed episode or causal intervention",
        "executor_model": settings.executor_model,
        "maximum_generation_calls": 1,
        "maximum_output_tokens": settings.executor_max_output_tokens,
        "maximum_cost_usd": str(maximum_cost),
        "automatic_retries": 0,
        "provider_continuation_message_id": continuation_id,
        "tools_executed": 0,
        "artifact_folder": str(artifacts.folder),
    }
    artifacts.write(
        "verification_config",
        result,
        {
            "framework_effective_messages": messages_to_dict(framework),
            "effective_messages": messages_to_dict(messages),
        },
    )
    try:
        with sentry_sdk.isolation_scope():
            sentry_sdk.ai.set_conversation_id(run_id)
            with sentry_sdk.start_span(
                name="Verify executor context",
                attributes={"sentry.op": "memory.verify", "experiment.source_run_id": source.name},
            ) as span:
                result["trace_id"] = span.trace_id
                response = calls.invoke(
                    model_factory(settings, role="executor"),
                    messages,
                    role="executor",
                    tools=schemas,
                )
                result.update(
                    status="verified",
                    response_stop_reason=response.response_metadata.get("stop_reason"),
                    proposed_tool_names=[c["name"] for c in response.tool_calls],
                    output_truncated=response.response_metadata.get("stop_reason") == "max_tokens",
                )
    except Exception as error:
        result.update(status="verification_error", error_type=type(error).__name__)
        if calls.last_failure:
            result["failure"] = {
                k: calls.last_failure[k]
                for k in (
                    "stage",
                    "http_status",
                    "provider_message_sanitized",
                    "missing_tool_call_ids",
                )
                if k in calls.last_failure
            }
    finally:
        result["usage"] = budget.report()
        artifacts.write("verification_result", result)
    return result
