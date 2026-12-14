import hashlib
import sqlite3
from decimal import Decimal
from pathlib import Path

from app.config import ROOT
from app.datasets.boston import NORMALIZATION_VERSION
from app.experiments.plans import Plan, plan_digest


def preflight(plan: Plan, database: Path) -> dict:
    checks = []

    def check(name, passed):
        checks.append({"check": name, "passed": bool(passed)})

    estimate = plan.estimate()
    check("estimate_within_plan_cap", estimate["fits_budget_estimate"])
    truth = ROOT / "scenarios/evaluations/boston-pets.json"
    check(
        "evaluator_hash_matches",
        truth.is_file() and hashlib.sha256(truth.read_bytes()).hexdigest() == plan.evaluator_sha256,
    )
    check("database_exists", database.is_file())
    ledger = None
    if database.is_file():
        # mode=ro cannot create or update a database. No Settings/.env access occurs here.
        connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            dataset = connection.execute(
                "SELECT imported_rows,rejected_rows,normalization_version FROM dataset_versions WHERE sha256=?",
                (plan.dataset_sha256,),
            ).fetchone()
            check("dataset_imported", dataset is not None and dataset[0] > 0 and dataset[1] == 0)
            check(
                "normalization_current", dataset is not None and dataset[2] == NORMALIZATION_VERSION
            )
            count = connection.execute(
                "SELECT COUNT(*) FROM accommodations WHERE source_sha=?", (plan.dataset_sha256,)
            ).fetchone()[0]
            check("catalog_count_matches_import", dataset is not None and count == dataset[0])
            check(
                "experiment_not_already_started",
                connection.execute(
                    "SELECT 1 FROM experiments WHERE id=?", (plan.experiment_id,)
                ).fetchone()
                is None,
            )
            rows = connection.execute(
                "SELECT COALESCE(actual_estimate_usd,reserved_usd),status FROM model_calls"
            ).fetchall()
            ledger = {
                "database_estimated_or_reserved_usd": str(
                    sum((Decimal(r[0]) for r in rows), Decimal(0))
                ),
                "unresolved_calls": sum(r[1] == "reserved" for r in rows),
            }
            check("no_unresolved_charges", ledger["unresolved_calls"] == 0)
        except sqlite3.DatabaseError:
            check("database_schema_valid", False)
        finally:
            connection.close()
    return {
        "experiment_id": plan.experiment_id,
        "plan_sha256": plan_digest(plan),
        "ready_for_confirmation": all(c["passed"] for c in checks),
        "paid_execution_authorized": False,
        "checks": checks,
        "estimate": estimate,
        "ledger": ledger,
        "scope": {
            "scenarios": sorted({e.scenario.scenario_id for e in plan.episodes}),
            "strategies": sorted({e.strategy for e in plan.episodes}),
            "executor_model": plan.executor_model,
            "executor_parallel_tool_calls": False,
            "summarizer_models": sorted({e.summarizer_model for e in plan.episodes}),
            "maximum_generation_calls": len(plan.episodes) * plan.max_model_calls,
            "effective_episode_cost_cap_usd": str(min(plan.per_episode_cap_usd, plan.cost_cap_usd)),
            "executor_output_cap_per_call": plan.executor_max_output_tokens,
            "summarizer_output_cap_per_call": plan.summary_tokens,
            "automatic_retries": 0,
        },
        "runtime_checks_pending": [
            "Credential/model access and Sentry ingestion are not verified offline.",
            "Runtime applies the stricter environment and plan limits; secrets are not read here.",
            "Use local content capture for forensic evidence; Sentry content capture is separate.",
            "Calls stop before exceeding estimated reservations; in-flight charges can still occur.",
        ],
    }
