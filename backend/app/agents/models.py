import time

import sentry_sdk
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.chat_models import convert_to_anthropic_tool
from langchain_core.messages import messages_to_dict

from app.config import Settings


def create_model(settings: Settings, *, role="executor"):
    if not settings.anthropic_api_key.get_secret_value():
        raise ValueError("Anthropic credential is not configured")
    name = settings.executor_model if role == "executor" else settings.summarizer_model
    supported = (
        {"claude-sonnet-4-6"}
        if role == "executor"
        else {"claude-sonnet-4-6", "claude-haiku-4-5-20251001"}
    )
    if name not in supported:
        raise ValueError("Model is outside the reviewed non-thinking isolation configuration")
    return ChatAnthropic(
        model=name,
        api_key=settings.anthropic_api_key,
        max_tokens=settings.executor_max_output_tokens
        if role == "executor"
        else settings.summary_token_budget,
        max_retries=0,
        timeout=settings.model_request_timeout_seconds,
        thinking={"type": "disabled"},
    )


class ModelCalls:
    def __init__(self, settings, budget, artifacts):
        self.settings, self.budget, self.artifacts = settings, budget, artifacts
        self.count = 0
        self.last_call_ids = {}

    def invoke(self, model, messages, *, role, tools=()):
        self.budget.check_cancelled()
        if self.count >= self.settings.max_model_calls_per_episode:
            raise RuntimeError("Episode total executor/summarizer call limit reached")
        name = (
            self.settings.executor_model if role == "executor" else self.settings.summarizer_model
        )
        maximum = (
            self.settings.executor_max_output_tokens
            if role == "executor"
            else self.settings.summary_token_budget
        )
        input_count = model.get_num_tokens_from_messages(messages, tools=tools or None)
        call_id = self.budget.reserve(name, input_count, maximum, role=role)
        self.count += 1
        self.last_call_ids[role] = call_id
        span = sentry_sdk.get_current_span()
        metadata = {
            "call_id": call_id,
            "model": name,
            "role": role,
            "trace_id": span.trace_id if span else None,
            "experiment_id": self.budget.experiment_id,
            "run_id": self.budget.run_id,
            "estimated_input_tokens": input_count,
            "max_output_tokens": maximum,
            "capture_boundary": "langchain_messages_before_provider_serialization",
        }
        self.artifacts.write(
            f"{role}_input",
            metadata,
            {
                "messages": messages_to_dict(messages),
                "tools": [convert_to_anthropic_tool(t) for t in tools],
            },
        )
        started = time.monotonic()
        try:
            self.budget.check_cancelled()
            response = (model.bind_tools(tools) if tools else model).invoke(messages)
            usage = response.usage_metadata
            if not usage:
                raise RuntimeError("Missing provider usage; cost reservation retained")
            self.budget.settle(call_id, usage["input_tokens"], usage["output_tokens"])
            self.artifacts.write(
                f"{role}_output",
                {
                    **metadata,
                    "usage": usage,
                    "stop_reason": response.response_metadata.get("stop_reason"),
                    "latency_seconds": time.monotonic() - started,
                },
                messages_to_dict([response]),
            )
            return response
        except Exception as error:
            self.artifacts.write(
                "model_call_failure", {**metadata, "error_type": type(error).__name__}
            )
            raise
