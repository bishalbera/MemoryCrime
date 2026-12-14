import hashlib
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import sentry_sdk
import sentry_sdk.ai
from langchain_core.messages import messages_from_dict
from pydantic import BaseModel, ConfigDict, Field

from app.agents.models import create_model
from app.agents.voyage import Voyage
from app.catalog import Catalog
from app.config import ROOT
from app.experiments.budget import Budget, BudgetExceeded, estimate
from app.experiments.evaluator import evaluate_reservations
from app.experiments.evidence import audit_episode
from app.experiments.plans import Plan
from app.memory.strategies import StockCompaction
from app.observability.tracing import Artifacts


def source_digest(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.json")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_source(folder):
    audit = audit_episode(folder)
    allowed = {
        "episode_incomplete",
        "model_call_failure_recorded",
        "checkpoint_executor_link_missing",
    }
    if any(i["code"] not in allowed for i in audit["issues"]):
        raise ValueError("Source evidence integrity failed")
    records = [json.loads(p.read_bytes()) for p in folder.glob("*.json")]

    def one(category):
        found = [r for r in records if r["category"] == category]
        if len(found) != 1:
            raise ValueError("Ambiguous source episode")
        return found[0]

    result, config = one("episode_result"), one("run_config")
    if result.get("status") != "budget_exhausted" or result["usage"]["unresolved_calls"]:
        raise ValueError("Only a settled budget pause can continue")
    cid = result["checkpoint_ids"][-1]
    failure = one("model_call_failure")
    if (
        failure.get("checkpoint_id") != cid
        or failure.get("stage") != "budget_reservation"
        or failure.get("call_id")
    ):
        raise ValueError("The paused call may have executed or failed ambiguously")
    snapshots = [
        r for r in records if r["category"] == "context_snapshot" and r["checkpoint_id"] == cid
    ]
    if len(snapshots) != 1:
        raise ValueError("Source checkpoint is ambiguous")
    snapshot = snapshots[0]
    archive = messages_from_dict(snapshot["content"]["archive"])
    framework = messages_from_dict(snapshot["content"]["framework_effective_messages"])
    events = sorted((r for r in records if r["category"] == "compaction"), key=lambda r: r["index"])
    if not events or snapshot["content"]["environment_state"]["reservations"]:
        raise ValueError("This continuation requires compacted memory and no existing reservation")
    ids = [m.id for m in archive[1:]]
    summarized = set().union(*(set(e["newly_summarized_ids"]) for e in events))
    if len(set(ids)) != len(ids) or not summarized or not summarized.issubset(ids):
        raise ValueError("Cannot reconstruct summary lineage")
    boundary = max(i for i, mid in enumerate(ids) if mid in summarized)
    if summarized != set(ids[: boundary + 1]):
        raise ValueError("Non-contiguous summary lineage is unsupported")
    # Read the original immutable experiment manifest, not the mutable current scenario file.
    manifest_folder = folder.parent / config["experiment_id"]
    manifests = list(manifest_folder.glob("manifest-*.json"))
    if len(manifests) != 1:
        raise ValueError("Source manifest missing")
    manifest = manifests[0]
    if (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        != manifest.with_suffix(".sha256").read_text().strip()
    ):
        raise ValueError("Source manifest checksum mismatch")
    original = Plan.model_validate(json.loads(manifest.read_bytes())["plan"])
    episodes = [
        e
        for e in original.episodes
        if e.scenario.scenario_id == config["scenario_id"]
        and e.strategy == config["strategy"]
        and e.summarizer_model == config["summarizer_model"]
        and e.repetition == config["repetition"]
    ]
    if len(episodes) != 1 or config["strategy"] != "stock_compaction":
        raise ValueError("Source scenario is ambiguous or unsupported")
    scenario = episodes[0].scenario
    script = [scenario.initial_request, *scenario.intermediate_requests, scenario.final_request]
    users = [m.content for m in archive if m.type == "human"]
    if users != script[: len(users)] or not 1 <= len(users) < len(script):
        raise ValueError("Source user turns do not match the frozen scenario")
    memory = StockCompaction(
        SimpleNamespace(
            summary_token_budget=config["summary_tokens"],
            context_target_tokens=config["target_tokens"],
            compaction_threshold=config["threshold"],
        ),
        None,
        None,
        None,
    )
    memory.restore(
        archive,
        framework,
        summary=snapshot["content"]["summary"],
        summarized_ids=summarized,
        last_id=ids[boundary],
        compactions=snapshot["compaction_index"],
    )
    return {
        "records": records,
        "result": result,
        "config": config,
        "snapshot": snapshot,
        "archive": archive,
        "framework": framework,
        "events": events,
        "summarized_ids": summarized,
        "last_id": ids[boundary],
        "remaining_requests": script[len(users) :],
        "evaluator_sha256": original.evaluator_sha256,
        "source_kind": audit["execution_kind"],
    }


class ContinuationPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[a-f0-9]{32}$")
    source_folder: Path
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_checkpoint_id: str
    maximum_cost_usd: Decimal = Field(default=Decimal(".20"), gt=0, le=1, allow_inf_nan=False)
    maximum_generation_calls: int = Field(default=6, ge=1, le=10)

    def digest(self):
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        ).hexdigest()

    def review(self):
        source = load_source(self.source_folder)
        if (
            source_digest(self.source_folder) != self.source_sha256
            or source["snapshot"]["checkpoint_id"] != self.source_checkpoint_id
        ):
            raise ValueError("Source changed after planning")
        available = source["result"]["max_model_calls"] - source["result"]["usage"]["calls"]
        if self.maximum_generation_calls > available:
            raise ValueError("Continuation exceeds the original remaining generation allowance")
        config = source["config"]
        forecast = (
            estimate(config["executor_model"], 20000, 3000)
            + estimate(config["summarizer_model"], 10000, config["summary_tokens"])
        ) * Decimal("1.35")
        return {
            "plan_id": self.id,
            "plan_sha256": self.digest(),
            "source_run_id": self.source_folder.name,
            "scope": "shared_prefix_continuation; not an independent episode",
            "pending_turn": "finish the existing tool-result turn",
            "remaining_user_requests": source["remaining_requests"],
            "executor_model": config["executor_model"],
            "summarizer_model": config["summarizer_model"],
            "estimated_usd": str(forecast),
            "maximum_cost_usd": str(self.maximum_cost_usd),
            "fits_budget_estimate": forecast <= self.maximum_cost_usd,
            "maximum_generation_calls": self.maximum_generation_calls,
            "automatic_retries": 0,
            "prefix_generation_calls": source["result"]["usage"]["calls"],
            "prefix_estimated_usd": source["result"]["usage"]["estimated_or_reserved_usd"],
            "forecast_assumptions": {
                "executor_input": 20000,
                "executor_output": 3000,
                "summary_input": 10000,
                "summary_output": config["summary_tokens"],
                "contingency": "1.35",
            },
            "paid_execution_authorized": False,
        }


def make_continuation(source_folder, *, maximum_cost=Decimal(".20"), maximum_calls=6):
    source = load_source(source_folder)
    return ContinuationPlan(
        source_folder=source_folder.resolve(),
        source_sha256=source_digest(source_folder),
        source_checkpoint_id=source["snapshot"]["checkpoint_id"],
        maximum_cost_usd=maximum_cost,
        maximum_generation_calls=maximum_calls,
    )


def run_continuation(store, settings, plan, *, model_factory=create_model, execution_kind="live"):
    review = plan.review()
    if (
        not review["fits_budget_estimate"]
        or plan.maximum_cost_usd > settings.max_experiment_cost_usd
    ):
        raise ValueError("Continuation estimate exceeds available configured cap")
    source = load_source(plan.source_folder)
    if execution_kind not in {"live", "mocked_test"} or (
        execution_kind == "live" and source["source_kind"] != "live"
    ):
        raise ValueError("Invalid continuation provenance")
    config, snapshot = source["config"], source["snapshot"]
    truth = ROOT / "scenarios/evaluations/boston-pets.json"
    if hashlib.sha256(truth.read_bytes()).hexdigest() != source["evaluator_sha256"]:
        raise ValueError("Evaluator changed from the original plan")
    settings = settings.model_copy(
        update={
            "executor_model": config["executor_model"],
            "summarizer_model": config["summarizer_model"],
            "compaction_threshold": config["threshold"],
            "context_target_tokens": config["target_tokens"],
            "summary_token_budget": config["summary_tokens"],
            "executor_max_output_tokens": min(
                config["executor_max_output_tokens"], settings.executor_max_output_tokens
            ),
            "max_model_calls_per_episode": min(
                plan.maximum_generation_calls, settings.max_model_calls_per_episode
            ),
        }
    )
    run_id = plan.id
    root = (
        settings.results_root
        if settings.results_root.is_absolute()
        else ROOT / settings.results_root
    )
    if (root / run_id).exists():
        raise ValueError("Continuation already started")
    artifacts = Artifacts(root, run_id, True, execution_kind=execution_kind)
    budget = Budget(store, run_id, settings.max_experiment_cost_usd, plan.maximum_cost_usd)
    result = {
        **review,
        "run_id": run_id,
        "source_checkpoint_id": plan.source_checkpoint_id,
        "execution_kind": execution_kind,
        "artifact_folder": str(artifacts.folder),
    }
    result.pop("paid_execution_authorized")
    artifacts.write("continuation_config", result)
    agent = None
    try:
        with sentry_sdk.isolation_scope():
            sentry_sdk.ai.set_conversation_id(run_id)
            with sentry_sdk.start_span(
                name="Continue paused trip",
                attributes={
                    "sentry.op": "experiment.continuation",
                    "experiment.source_run_id": plan.source_folder.name,
                    "experiment.source_checkpoint_id": plan.source_checkpoint_id,
                    "experiment.variant": "shared_prefix_continuation",
                },
            ) as span:
                result["trace_id"] = span.trace_id
                catalog = Catalog(store)
                if snapshot["content"]["environment_state"]["itinerary"]:
                    catalog.itinerary(run_id, snapshot["content"]["environment_state"]["itinerary"])
                agent = Voyage(
                    catalog,
                    settings,
                    budget,
                    artifacts,
                    model=model_factory(settings, role="executor"),
                    summarizer=model_factory(settings, role="summarizer"),
                    strategy="stock_compaction",
                    session_id=run_id,
                )
                agent.history = source["archive"]
                agent.parent_checkpoint_id = plan.source_checkpoint_id
                with sentry_sdk.start_span(
                    name="Restore paused memory", attributes={"sentry.op": "memory.restore"}
                ):
                    agent.memory.restore(
                        source["archive"],
                        source["framework"],
                        summary=snapshot["content"]["summary"],
                        summarized_ids=source["summarized_ids"],
                        last_id=source["last_id"],
                        compactions=snapshot["compaction_index"],
                    )
                    artifacts.write(
                        "restored_checkpoint",
                        {"source_checkpoint_id": plan.source_checkpoint_id},
                        snapshot["content"],
                    )
                agent.continue_turn()
                for request in source["remaining_requests"]:
                    agent.turn(request)
                with sentry_sdk.start_span(
                    name="Evaluate continued reservation",
                    attributes={"sentry.op": "experiment.evaluate"},
                ) as evaluation:
                    result["action_evaluation"] = evaluate_reservations(catalog, run_id, truth)
                    result["status"] = result["action_evaluation"]["status"]
                    evaluation.set_attribute("experiment.outcome", result["status"])
                    if result["status"] == "violation":
                        sentry_sdk.capture_message(
                            "Continued simulated reservation violates reviewed pet requirement",
                            level="warning",
                        )
    except BudgetExceeded:
        result["status"] = "budget_exhausted"
    except KeyboardInterrupt:
        result["status"] = "interrupted"
    except Exception as error:
        result.update(status="execution_error", error_type=type(error).__name__)
    finally:
        result["usage"] = budget.report()
        if agent:
            result.update(
                checkpoint_ids=agent.checkpoint_ids,
                new_compactions=len(agent.memory.events),
                prefix_compactions=snapshot["compaction_index"],
            )
        artifacts.write("continuation_result", result)
    return result
