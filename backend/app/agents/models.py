import re
import time
from uuid import uuid4

import sentry_sdk
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.chat_models import convert_to_anthropic_tool
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, messages_to_dict

from app.config import Settings


class InvalidToolSequence(ValueError):
    def __init__(self, missing=(), unexpected=()):
        super().__init__("Tool calls and results are incomplete at the context boundary")
        self.missing_tool_call_ids = sorted(missing)
        self.unexpected_tool_result_ids = sorted(unexpected)


class EmptyProviderConversation(ValueError):
    pass


def validate_tool_sequence(messages):
    if not messages or all(isinstance(m, SystemMessage) for m in messages):
        raise EmptyProviderConversation("Provider requires at least one conversation message")
    pending = set()
    for message in messages:
        if isinstance(message, ToolMessage):
            if message.tool_call_id not in pending:
                raise InvalidToolSequence(unexpected=[message.tool_call_id])
            pending.remove(message.tool_call_id)
        else:
            if pending:
                raise InvalidToolSequence(missing=pending)
            if isinstance(message, AIMessage):
                pending = {call["id"] for call in message.tool_calls}
                if isinstance(message.content, list):
                    pending.update(
                        b["id"]
                        for b in message.content
                        if isinstance(b, dict) and b.get("type") == "tool_use"
                    )
    if pending:
        raise InvalidToolSequence(missing=pending)


def failure_details(error, settings):
    """Retain actionable provider diagnostics without exception/request/header dumps."""
    status = getattr(error, "status_code", None)
    result = {
        "error_type": type(error).__name__,
        "http_status": status if isinstance(status, int) else None,
    }
    if isinstance(error, InvalidToolSequence):
        result.update(
            missing_tool_call_ids=error.missing_tool_call_ids,
            unexpected_tool_result_ids=error.unexpected_tool_result_ids,
        )
    body = getattr(error, "body", None)
    detail = body.get("error", body) if isinstance(body, dict) else None
    if isinstance(detail, dict) and isinstance(detail.get("message"), str):
        message = detail["message"]
        for secret in (settings.anthropic_api_key, settings.sentry_dsn):
            value = secret.get_secret_value()  # Runtime redaction only; never output this value.
            if value:
                message = message.replace(value, "[REDACTED]")
        message = re.sub(r"sk-ant-[A-Za-z0-9_-]+", "[REDACTED]", message)
        result["provider_message_sanitized"] = message[:1000]
    return result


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
        self.last_failure = None

    def invoke(self, model, messages, *, role, tools=(), checkpoint_id=None):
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
        span = sentry_sdk.get_current_span()
        metadata = {
            "attempt_id": str(uuid4()),
            "model": name,
            "role": role,
            "trace_id": span.trace_id if span else None,
            "experiment_id": self.budget.experiment_id,
            "run_id": self.budget.run_id,
            "max_output_tokens": maximum,
            "capture_boundary": "langchain_messages_before_provider_serialization",
            "checkpoint_id": checkpoint_id,
            "tool_choice": {"type": "none"} if role == "summarizer" and tools else None,
            "parallel_tool_calls": False if role == "executor" and tools else None,
        }
        content = {
            "messages": messages_to_dict(messages),
            "tools": [convert_to_anthropic_tool(t) for t in tools],
        }
        # Count-token requests can fail before a billable generation is reserved.
        # Preserve this boundary without storing provider exception text/headers.
        self.artifacts.write("model_preparation", metadata, content)
        started = time.monotonic()
        stage = "request_validation"
        try:
            validate_tool_sequence(messages)
            stage = "token_count"
            input_count = model.get_num_tokens_from_messages(messages, tools=tools or None)
            metadata["token_count_latency_seconds"] = time.monotonic() - started
            stage = "budget_reservation"
            call_id = self.budget.reserve(name, input_count, maximum, role=role)
            self.count += 1
            self.last_call_ids[role] = call_id
            metadata.update(call_id=call_id, estimated_input_tokens=input_count)
            self.artifacts.write(f"{role}_input", metadata, content)
            self.budget.check_cancelled()
            stage = "generation"
            if role == "summarizer" and tools:
                # Schemas make historical tool-use messages valid. This model only summarizes.
                bound = model.bind_tools(tools, tool_choice={"type": "none"})
            else:
                bound = model.bind_tools(tools, parallel_tool_calls=False) if tools else model
            generation_started = time.monotonic()
            response = bound.invoke(messages)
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
                    "latency_seconds": time.monotonic() - generation_started,
                },
                messages_to_dict([response]),
            )
            if role == "summarizer" and response.tool_calls:
                raise RuntimeError("Summarizer returned a tool call despite disabled tool use")
            return response
        except Exception as error:
            self.last_failure = {
                **metadata,
                "stage": stage,
                **failure_details(error, self.settings),
            }
            self.artifacts.write(
                "model_call_failure",
                self.last_failure,
            )
            raise
