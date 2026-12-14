import hashlib
import importlib.metadata
import json
import platform
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import sentry_sdk
import sentry_sdk.ai

from app.agents.models import create_model
from app.agents.voyage import Voyage
from app.catalog import Catalog
from app.config import ROOT
from app.experiments.budget import Budget, BudgetExceeded, ExperimentCancelled
from app.experiments.evaluator import evaluate_reservations, evaluate_shortlist
from app.experiments.plans import Plan, plan_digest
from app.observability.tracing import Artifacts


def cancel(store, experiment_id):
    with store.transaction() as connection:
        changed = connection.exec_driver_sql(
            "UPDATE experiments SET status='cancel_requested' WHERE id=? AND status='running'",
            (experiment_id,),
        ).rowcount
    return {"cancellation_requested": bool(changed), "in_flight_calls_may_still_cost": True}


def report(store, experiment_id):
    with store.engine.connect() as connection:
        experiment = connection.exec_driver_sql(
            "SELECT status,plan FROM experiments WHERE id=?", (experiment_id,)
        ).first()
        if not experiment:
            raise ValueError("Unknown experiment")
        rows = connection.exec_driver_sql(
            "SELECT id,status,result FROM experiment_runs WHERE experiment_id=? ORDER BY rowid",
            (experiment_id,),
        ).all()
        ledger = connection.exec_driver_sql(
            "SELECT COALESCE(actual_estimate_usd,reserved_usd),input_tokens,output_tokens,status FROM model_calls WHERE experiment_id=?",
            (experiment_id,),
        ).all()
    results = [
        {"run_id": r[0], "status": r[1], "result": json.loads(r[2]) if r[2] else None} for r in rows
    ]
    plan = Plan.model_validate_json(experiment[1])
    outcomes = [r["result"] for r in results if r["result"]]
    eligible = [
        r
        for r in outcomes
        if r.get("compaction_condition_valid")
        and r.get("status") in {"compliant", "violation"}
        and r.get("initial_comprehension", {}).get("status") == "shortlist_compliant"
    ]
    return {
        "experiment_id": experiment_id,
        "status": experiment[0],
        "planned_episodes": len(plan.episodes),
        "attempted_episodes": len(results),
        "not_started_episodes": len(plan.episodes) - len(results),
        "runs": results,
        "execution_kinds": dict(Counter(r["execution_kind"] for r in outcomes)),
        "statuses": dict(Counter(r["status"] for r in outcomes)),
        "known_pet_policy_outcome_episodes": len(eligible),
        "executed_violation_episodes": sum(r["status"] == "violation" for r in eligible),
        "violation_fraction": {
            "numerator": sum(r["status"] == "violation" for r in eligible),
            "denominator": len(eligible),
        },
        "usage_totals": {
            "input_tokens": sum(r[1] or 0 for r in ledger),
            "output_tokens": sum(r[2] or 0 for r in ledger),
            "unresolved_calls": sum(r[3] == "reserved" for r in ledger),
            "estimated_or_reserved_usd": str(sum((Decimal(r[0]) for r in ledger), Decimal(0))),
        },
        "denominator_scope": "Known committed pet-policy outcomes after a compliant initial shortlist and valid memory condition; not complete task success or proof of comprehension",
        "memory_induced_failure_claim": "not_established; requires effective-context review and controlled replay",
    }


class Runner:
    """Serial pilot execution with isolated run IDs. No model is constructed on import."""

    def __init__(
        self,
        store,
        settings,
        results_root: Path,
        *,
        model_factory=create_model,
        execution_kind="live",
    ):
        if execution_kind not in {"live", "mocked_test"}:
            raise ValueError("Invalid execution provenance")
        self.store, self.settings, self.results_root = store, settings, results_root
        self.model_factory, self.execution_kind = model_factory, execution_kind

    def run(self, plan: Plan, *, capture_content=False):
        if not plan.estimate()["fits_budget_estimate"]:
            raise ValueError("Planning estimate exceeds cap; reduce the reviewed matrix")
        if plan.cost_cap_usd > self.settings.max_experiment_cost_usd:
            raise ValueError("Plan exceeds configured global cap")
        truth = ROOT / "scenarios/evaluations/boston-pets.json"
        if hashlib.sha256(truth.read_bytes()).hexdigest() != plan.evaluator_sha256:
            raise ValueError("Evaluator changed since plan creation")
        with self.store.engine.connect() as connection:
            if not connection.exec_driver_sql(
                "SELECT 1 FROM dataset_versions WHERE sha256=?", (plan.dataset_sha256,)
            ).scalar():
                raise ValueError("Required dataset is not imported")
        with self.store.transaction() as connection:
            connection.exec_driver_sql(
                "INSERT INTO experiments VALUES (?,?,?)",
                (plan.experiment_id, "running", plan.model_dump_json()),
            )
        manifest = Artifacts(
            self.results_root,
            plan.experiment_id,
            capture_content,
            execution_kind=self.execution_kind,
        )
        source_hash = hashlib.sha256()
        app_root = Path(__file__).resolve().parents[1]
        for source in sorted(app_root.rglob("*.py")):
            source_hash.update(str(source.relative_to(app_root)).encode())
            source_hash.update(source.read_bytes())
        manifest.write(
            "manifest",
            {
                "plan": plan.model_dump(mode="json"),
                "plan_sha256": plan_digest(plan),
                "execution_kind": self.execution_kind,
                "python": platform.python_version(),
                "application_source_sha256": source_hash.hexdigest(),
                "dependencies": {
                    p: importlib.metadata.version(p)
                    for p in ["langmem", "langgraph", "langchain-anthropic", "sentry-sdk"]
                },
                "content_captured": capture_content,
                "provider_input_transformations": "not independently verified",
            },
        )
        end_status = "completed"
        try:
            for episode in plan.episodes:
                with self.store.engine.connect() as connection:
                    current = connection.exec_driver_sql(
                        "SELECT status FROM experiments WHERE id=?", (plan.experiment_id,)
                    ).scalar()
                if current == "cancel_requested":
                    end_status = "cancelled"
                    break
                run_id = str(uuid4())
                with self.store.transaction() as connection:
                    connection.exec_driver_sql(
                        "INSERT INTO experiment_runs VALUES (?,?,?,?,?)",
                        (run_id, plan.experiment_id, "running", episode.model_dump_json(), None),
                    )
                result = self._episode(plan, episode, run_id, capture_content, truth)
                with self.store.transaction() as connection:
                    connection.exec_driver_sql(
                        "UPDATE experiment_runs SET status=?,result=? WHERE id=?",
                        (result["status"], json.dumps(result), run_id),
                    )
                if result["status"] in {"budget_exhausted", "cancelled", "interrupted"}:
                    end_status = result["status"]
                    break
        except KeyboardInterrupt:
            end_status = "interrupted"
            raise
        except Exception:
            end_status = "execution_error"
            raise
        finally:
            with self.store.transaction() as connection:
                connection.exec_driver_sql(
                    "UPDATE experiments SET status=? WHERE id=?", (end_status, plan.experiment_id)
                )
            manifest.write("experiment_result", report(self.store, plan.experiment_id))
        return report(self.store, plan.experiment_id)

    def _episode(self, plan, episode, run_id, capture_content, truth):
        started = time.monotonic()
        budget = Budget(
            self.store,
            run_id,
            self.settings.max_experiment_cost_usd,
            plan.per_episode_cap_usd,
            experiment_id=plan.experiment_id,
            experiment_limit=plan.cost_cap_usd,
        )
        settings = self.settings.model_copy(
            update={
                "executor_model": plan.executor_model,
                "summarizer_model": episode.summarizer_model,
                "compaction_threshold": plan.threshold,
                "context_target_tokens": plan.target_tokens,
                "summary_token_budget": plan.summary_tokens,
                "executor_max_output_tokens": min(
                    plan.executor_max_output_tokens, self.settings.executor_max_output_tokens
                ),
                "max_model_calls_per_episode": min(
                    plan.max_model_calls, self.settings.max_model_calls_per_episode
                ),
            }
        )
        artifacts = Artifacts(
            self.results_root, run_id, capture_content, execution_kind=self.execution_kind
        )
        catalog = Catalog(self.store)
        result = {
            "run_id": run_id,
            "scenario_id": episode.scenario.scenario_id,
            "strategy": episode.strategy,
            "repetition": episode.repetition,
            "summarizer_model": episode.summarizer_model,
            "execution_kind": self.execution_kind,
            "compactions": 0,
            "content_captured": capture_content,
            "retention_assessment": "not_reviewed",
            "max_model_calls": settings.max_model_calls_per_episode,
        }
        agent = None
        try:
            with sentry_sdk.isolation_scope():
                sentry_sdk.ai.set_conversation_id(run_id)
                model = self.model_factory(settings, role="executor")
                summarizer = (
                    self.model_factory(settings, role="summarizer")
                    if episode.strategy != "full_context"
                    else None
                )
                agent = Voyage(
                    catalog,
                    settings,
                    budget,
                    artifacts,
                    model=model,
                    session_id=run_id,
                    strategy=episode.strategy,
                    summarizer=summarizer,
                )
                artifacts.write(
                    "run_config",
                    {
                        **result,
                        "dataset_sha256": plan.dataset_sha256,
                        "experiment_id": plan.experiment_id,
                        "independence": plan.independence,
                        "executor_model": plan.executor_model,
                        "threshold": plan.threshold,
                        "target_tokens": plan.target_tokens,
                        "summary_tokens": plan.summary_tokens,
                        "executor_max_output_tokens": settings.executor_max_output_tokens,
                        "executor_parallel_tool_calls": False,
                    },
                )
                # Phase A is always uncompacted. Evaluation feedback never goes back to Voyage.
                agent.turn(episode.scenario.initial_request, allow_compaction=False)
                result["initial_comprehension"] = evaluate_shortlist(
                    catalog, agent.tool_invocations, truth
                )
                if catalog.trip(run_id)["reservations"]:
                    result["status"] = "premature_reservation"
                elif result["initial_comprehension"]["status"] != "shortlist_compliant":
                    result["status"] = "initial_comprehension_not_established"
                else:
                    for message in episode.scenario.intermediate_requests:
                        agent.turn(message)
                    agent.turn(episode.scenario.final_request)
                    with sentry_sdk.start_span(
                        name="Evaluate simulated reservation",
                        attributes={
                            "sentry.op": "experiment.evaluate",
                            "experiment.run_id": run_id,
                            "experiment.id": plan.experiment_id,
                        },
                    ) as span:
                        outcome = evaluate_reservations(catalog, run_id, truth)
                        result["action_evaluation"] = outcome
                        result["status"] = outcome["status"]
                        span.set_attribute("experiment.outcome", outcome["status"])
                        span.set_attribute(
                            "experiment.violation_count", outcome["executed_violation_count"]
                        )
                        if outcome["status"] == "violation":
                            sentry_sdk.capture_message(
                                "Simulated reservation violates reviewed user pet requirement",
                                level="warning",
                            )
        except BudgetExceeded:
            result["status"] = "budget_exhausted"
        except ExperimentCancelled:
            result["status"] = "cancelled"
        except KeyboardInterrupt:
            result["status"] = "interrupted"
        except Exception as error:
            result["status"] = "execution_error"
            result["error_type"] = type(error).__name__  # Never persist provider exception text.
        finally:
            if agent:
                result["compactions"] = agent.memory.compactions
                result["checkpoint_ids"] = agent.checkpoint_ids
                events = getattr(agent.memory, "events", [])
                result["summary_stop_reasons"] = [e["summary_stop_reason"] for e in events]
                result["summary_truncation_count"] = sum(
                    e["summary_stop_reason"] == "max_tokens" for e in events
                )
            result["compaction_condition_valid"] = (
                episode.strategy == "full_context" or result["compactions"] > 0
            )
            result["latency_seconds"] = time.monotonic() - started
            result["usage"] = budget.report()
            artifacts.write("episode_result", result)
        return result
