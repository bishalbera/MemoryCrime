from decimal import Decimal
from uuid import uuid4

from app.database.store import Store

# USD per million tokens, documentation observed 2026-12-11. Unknown models fail closed.
RATES = {
    "claude-sonnet-4-6": (Decimal("3"), Decimal("15")),
    "claude-haiku-4-5-20251001": (Decimal("1"), Decimal("5")),
    "claude-sonnet-5-5": (Decimal("2"), Decimal("10")),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
}


class BudgetExceeded(RuntimeError):
    pass


class ExperimentCancelled(RuntimeError):
    pass


def estimate(model: str, input_tokens: int, output_tokens: int) -> Decimal:
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Negative usage")
    if model not in RATES:
        raise ValueError("Model has no reviewed pricing configuration")
    if model == "claude-haiku-5-5" and input_tokens > 100000:
        rates = Decimal("0.50"), Decimal("2.50")
    else:
        rates = RATES[model]
    return (input_tokens * rates[0] + output_tokens * rates[1]) / Decimal(1000000)


def reservation_estimate(model: str, input_tokens: int, max_output: int) -> Decimal:
    return estimate(model, int(input_tokens * 1.2) + 128, max_output)


def _total(rows):
    # Unknown/failed attempts keep their reservation. No assumed refund after a timeout.
    return sum((Decimal(r[0]) for r in rows), Decimal(0))


class Budget:
    def __init__(
        self,
        store: Store,
        run_id: str,
        global_limit: Decimal,
        run_limit: Decimal,
        *,
        experiment_id: str = "",
        experiment_limit: Decimal | None = None,
    ):
        if min(global_limit, run_limit) <= 0:
            raise ValueError("Budget must be positive")
        self.store, self.run_id = store, run_id
        self.global_limit, self.run_limit = global_limit, run_limit
        self.experiment_id = experiment_id
        self.experiment_limit = experiment_limit

    def check_cancelled(self):
        if self.experiment_id:
            with self.store.engine.connect() as connection:
                status = connection.exec_driver_sql(
                    "SELECT status FROM experiments WHERE id=?", (self.experiment_id,)
                ).scalar()
            if status in {"cancel_requested", "cancelled"}:
                raise ExperimentCancelled("Experiment cancellation requested")

    def reserve(self, model: str, input_tokens: int, max_output: int, role="executor") -> str:
        self.check_cancelled()
        # Provider counting is an estimate; leave a margin rather than treating it as billed usage.
        amount = reservation_estimate(model, input_tokens, max_output)
        call_id = str(uuid4())
        with self.store.transaction() as connection:
            if self.experiment_id:
                status = connection.exec_driver_sql(
                    "SELECT status FROM experiments WHERE id=?", (self.experiment_id,)
                ).scalar()
                if status in {"cancel_requested", "cancelled"}:
                    raise ExperimentCancelled("Experiment cancellation requested")
            total = _total(
                connection.exec_driver_sql(
                    "SELECT COALESCE(actual_estimate_usd,reserved_usd) FROM model_calls"
                ).all()
            )
            run_total = _total(
                connection.exec_driver_sql(
                    "SELECT COALESCE(actual_estimate_usd,reserved_usd) FROM model_calls WHERE run_id=?",
                    (self.run_id,),
                ).all()
            )
            if total + amount > self.global_limit or run_total + amount > self.run_limit:
                raise BudgetExceeded("Next model call exceeds the available estimated budget")
            if self.experiment_id and self.experiment_limit is not None:
                experiment_total = _total(
                    connection.exec_driver_sql(
                        "SELECT COALESCE(actual_estimate_usd,reserved_usd) FROM model_calls WHERE experiment_id=?",
                        (self.experiment_id,),
                    ).all()
                )
                if experiment_total + amount > self.experiment_limit:
                    raise BudgetExceeded("Experiment budget exhausted")
            connection.exec_driver_sql(
                "INSERT INTO model_calls VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    call_id,
                    self.run_id,
                    model,
                    role,
                    str(amount),
                    None,
                    "reserved",
                    None,
                    None,
                    self.experiment_id,
                ),
            )
        return call_id

    def settle(self, call_id: str, input_tokens: int, output_tokens: int):
        with self.store.transaction() as connection:
            row = connection.exec_driver_sql(
                "SELECT model,status FROM model_calls WHERE id=? AND run_id=?",
                (call_id, self.run_id),
            ).first()
            if not row or row[1] != "reserved":
                raise ValueError("Call is unknown or already settled")
            amount = estimate(row[0], input_tokens, output_tokens)
            connection.exec_driver_sql(
                "UPDATE model_calls SET actual_estimate_usd=?,status='reported_usage',input_tokens=?,output_tokens=? WHERE id=?",
                (str(amount), input_tokens, output_tokens, call_id),
            )

    def report(self) -> dict:
        with self.store.engine.connect() as connection:
            rows = connection.exec_driver_sql(
                "SELECT COALESCE(actual_estimate_usd,reserved_usd),status,role,input_tokens,output_tokens FROM model_calls WHERE run_id=?",
                (self.run_id,),
            ).all()
        return {
            "cost_basis": "estimated_from_usage_or_unresolved_reservation",
            "estimated_or_reserved_usd": str(_total(rows)),
            "calls": len(rows),
            "unresolved_calls": sum(r[1] == "reserved" for r in rows),
            "input_tokens": sum(r[3] or 0 for r in rows),
            "output_tokens": sum(r[4] or 0 for r in rows),
            "calls_by_role": {
                role: sum(r[2] == role for r in rows) for role in {r[2] for r in rows}
            },
        }
