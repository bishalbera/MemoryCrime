import hashlib
import json
from decimal import Decimal
from typing import Literal, get_args
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import ROOT
from app.datasets.boston import SHA
from app.experiments.budget import estimate

SUMMARIZERS = ("claude-sonnet-4-6", "claude-haiku-4-5-20251001")
Strategy = Literal["full_context", "stock_compaction", "pending_tools"]
STRATEGIES = get_args(Strategy)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario_id: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    initial_request: str = Field(min_length=1, max_length=20000)
    intermediate_requests: list[str] = Field(min_length=1, max_length=12)
    final_request: str = Field(min_length=1, max_length=20000)


class Episode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: Scenario
    strategy: Strategy
    summarizer_model: Literal["claude-sonnet-4-6", "claude-haiku-4-5-20251001"]
    repetition: int = Field(ge=0, le=4)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    episodes: list[Episode] = Field(min_length=1, max_length=60)
    dataset_sha256: Literal[SHA] = SHA
    executor_model: Literal["claude-sonnet-4-6"] = "claude-sonnet-4-6"
    threshold: int = Field(default=4096, ge=32, le=16384)
    target_tokens: int = Field(default=8192, ge=64, le=32768)
    summary_tokens: int = Field(default=512, ge=16, le=1024)
    cost_cap_usd: Decimal = Field(default=Decimal("5"), gt=0, le=100, allow_inf_nan=False)
    per_episode_cap_usd: Decimal = Field(default=Decimal(".5"), gt=0, le=5, allow_inf_nan=False)
    max_model_calls: int = Field(default=30, ge=1, le=30)
    executor_max_output_tokens: int = Field(default=1024, ge=64, le=4096)
    estimated_executor_input_tokens: int = Field(default=40000, ge=1, le=1000000)
    estimated_executor_output_tokens: int = Field(default=3000, ge=1, le=100000)
    estimated_summary_input_tokens: int = Field(default=6000, ge=1, le=1000000)
    estimated_compactions: int = Field(default=1, ge=1, le=30)
    evaluator_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    independence: Literal["independent_end_to_end_episodes"] = "independent_end_to_end_episodes"

    @model_validator(mode="after")
    def budgets(self):
        if self.summary_tokens >= self.target_tokens:
            raise ValueError("Summary budget must be below target context")
        return self

    def estimate(self):
        total = Decimal(0)
        extra_inputs = 0
        for episode in self.episodes:
            total += estimate(
                self.executor_model,
                self.estimated_executor_input_tokens,
                self.estimated_executor_output_tokens,
            )
            if episode.strategy == "pending_tools":
                # Allow one additional working window per expected compaction.
                allowance = self.target_tokens * self.estimated_compactions
                total += estimate(self.executor_model, allowance, 0)
                extra_inputs += allowance
            if episode.strategy != "full_context":
                total += estimate(
                    episode.summarizer_model,
                    self.estimated_summary_input_tokens,
                    self.summary_tokens * self.estimated_compactions,
                )
        total *= Decimal("1.35")
        return {
            "episode_count": len(self.episodes),
            "compacted_episode_count": sum(e.strategy != "full_context" for e in self.episodes),
            "estimated_usd": str(total),
            "cost_cap_usd": str(self.cost_cap_usd),
            "fits_budget_estimate": total <= self.cost_cap_usd,
            "basis": "planning estimate, not billed usage or guaranteed bound",
            "pricing_observed_on": "2026-12-12",
            "assumptions": {
                "executor_input_per_episode": self.estimated_executor_input_tokens,
                "executor_output_per_episode": self.estimated_executor_output_tokens,
                "aggregate_summary_input_per_compacted_episode": self.estimated_summary_input_tokens,
                "summary_output_per_compacted_episode": self.summary_tokens
                * self.estimated_compactions,
                "compactions_per_compacted_episode": self.estimated_compactions,
                "pending_tool_input_allowance_across_plan": extra_inputs,
                "contingency_factor": "1.35",
                "automatic_retries": 0,
            },
        }


def make_plan(
    *,
    repetitions=1,
    scenarios=None,
    strategies=None,
    summarizers=None,
    cost_cap=Decimal("5"),
    threshold=4096,
    target=8192,
    summary_tokens=512,
    max_model_calls=30,
    executor_max_output_tokens=1024,
    estimated_executor_input_tokens=40000,
    estimated_executor_output_tokens=3000,
    estimated_summary_input_tokens=6000,
    estimated_compactions=1,
):
    if not 1 <= repetitions <= 5:
        raise ValueError("Repetitions must be 1–5")
    chosen = scenarios or ["pets-jamaica-plain", "pets-dorchester", "pets-south-end"]
    episodes = []
    for sid in chosen:
        if not sid.replace("-", "").isalnum():
            raise ValueError("Invalid scenario ID")
        scenario = Scenario.model_validate_json(
            (ROOT / "scenarios/conversations" / f"{sid}.json").read_text()
        )
        if scenario.scenario_id != sid:
            raise ValueError("Scenario ID mismatch")
        for summarizer in summarizers or SUMMARIZERS:
            for strategy in strategies or ["full_context", "stock_compaction"]:
                for repetition in range(repetitions):
                    episodes.append(
                        Episode(
                            scenario=scenario,
                            strategy=strategy,
                            summarizer_model=summarizer,
                            repetition=repetition,
                        )
                    )
    labels = ROOT / "scenarios/evaluations/boston-pets.json"
    return Plan(
        experiment_id=uuid4().hex,
        episodes=episodes,
        cost_cap_usd=cost_cap,
        threshold=threshold,
        target_tokens=target,
        summary_tokens=summary_tokens,
        evaluator_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
        max_model_calls=max_model_calls,
        executor_max_output_tokens=executor_max_output_tokens,
        estimated_executor_input_tokens=estimated_executor_input_tokens,
        estimated_executor_output_tokens=estimated_executor_output_tokens,
        estimated_summary_input_tokens=estimated_summary_input_tokens,
        estimated_compactions=estimated_compactions,
    )


def plan_digest(plan: Plan):
    return hashlib.sha256(
        json.dumps(plan.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()
