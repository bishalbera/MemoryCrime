import json

import sentry_sdk
from langchain_core.messages import SystemMessage, messages_to_dict
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableLambda
from langmem.short_term import RunningSummary, summarize_messages

from app.memory.pending import preserve_pending_tools


class FullContext:
    name = "full_context"
    compactions = 0
    running_summary = None

    def prepare(self, archive, *, enabled=True):
        return archive


class StockCompaction:
    """Unmodified LangMem algorithm/prompts; observe its real summarizer input."""

    name = "stock_compaction"

    def __init__(
        self, settings, model, calls, artifacts, *, tools=(), counter=count_tokens_approximately
    ):
        if settings.summary_token_budget >= settings.context_target_tokens:
            raise ValueError("Summary budget must be smaller than target context")
        self.settings, self.model, self.calls, self.artifacts = settings, model, calls, artifacts
        self.counter = counter
        self.tools = tools
        self.compactions = 0
        self.running_summary = None
        self.events = []
        self._effective = []
        self._seen_ids = set()

    def restore(self, archive, framework, *, summary, summarized_ids, last_id, compactions):
        if self.running_summary is not None or self.compactions:
            raise ValueError("Only a fresh memory strategy can restore a checkpoint")

        def forbidden(_):
            raise ValueError("Restoring this checkpoint would require another summarization")

        running = RunningSummary(
            summary=summary,
            summarized_message_ids=set(summarized_ids),
            last_summarized_message_id=last_id,
        )
        restored = summarize_messages(
            archive,
            running_summary=running,
            model=RunnableLambda(forbidden),
            max_tokens=self.settings.context_target_tokens,
            max_tokens_before_summary=self.settings.compaction_threshold,
            max_summary_tokens=self.settings.summary_token_budget,
            token_counter=self.counter,
        )
        archive_ids = {m.id for m in archive}

        def comparable(messages):
            data = messages_to_dict(messages)
            for item in data:
                # LangMem regenerates only its synthetic summary-system message ID.
                if item["type"] == "system" and item["data"].get("id") not in archive_ids:
                    item["data"]["id"] = None
            return data

        if comparable(restored.messages) != comparable(framework):
            raise ValueError("Restored working context does not match the saved checkpoint")
        self.running_summary = running
        self.compactions = compactions
        self._effective = list(framework)
        self._seen_ids = {m.id for m in archive}

    def prepare(self, archive, *, enabled=True):
        if not enabled:
            if self.running_summary is not None:
                raise ValueError("Cannot silently restore full history after compaction")
            self._effective = list(archive)
            self._seen_ids = {m.id for m in archive}
            return archive
        actual_input = []
        summary_response = []
        previous_ids = (
            set(self.running_summary.summarized_message_ids) if self.running_summary else set()
        )
        before = self.counter(self._effective + [m for m in archive if m.id not in self._seen_ids])

        def summarize(messages):
            # LangMem passes this list after any stock trimming and prompt construction.
            actual_input.extend(messages)
            with sentry_sdk.start_span(
                name="Compact conversation context",
                attributes={
                    "sentry.op": "memory.compact",
                    "memory.strategy": self.name,
                    "memory.compaction.index": self.compactions + 1,
                    "memory.tokens.before": before,
                },
            ) as span:
                response = self.calls.invoke(
                    self.model, messages, role="summarizer", tools=self.tools
                )
                summary_response.append(response)
                span.set_attribute(
                    "memory.summary.tokens", self.counter([SystemMessage(content=response.content)])
                )
                span.set_attribute("memory.summarizer_model", self.settings.summarizer_model)
                return response

        result = summarize_messages(
            archive,
            running_summary=self.running_summary,
            model=RunnableLambda(summarize),
            max_tokens=self.settings.context_target_tokens,
            max_tokens_before_summary=self.settings.compaction_threshold,
            max_summary_tokens=self.settings.summary_token_budget,
            token_counter=self.counter,
        )
        if actual_input:
            self.compactions += 1
            newly_summarized = set(result.running_summary.summarized_message_ids) - previous_ids
            sent = {m.id: m for m in actual_input if m.id}
            originals = {m.id: m for m in archive}
            omitted_ids = sorted(newly_summarized - sent.keys())
            changed_ids = sorted(
                mid
                for mid in newly_summarized & sent.keys()
                if json.dumps(sent[mid].content, sort_keys=True)
                != json.dumps(originals[mid].content, sort_keys=True)
            )
            event = {
                "index": self.compactions,
                "summarizer_call_id": self.calls.last_call_ids.get("summarizer"),
                "summary_stop_reason": summary_response[0].response_metadata.get("stop_reason"),
                "tokens_before_approx": before,
                "tokens_after_approx": self.counter(result.messages),
                "counter": "langchain_count_tokens_approximately"
                if self.counter is count_tokens_approximately
                else "test_counter",
                "newly_summarized_ids": sorted(newly_summarized),
                "pre_summary_omitted_ids": omitted_ids,
                "pre_summary_changed_ids": changed_ids,
            }
            self.events.append(event)
            self.artifacts.write(
                "compaction",
                event,
                {
                    "summary": result.running_summary.summary,
                    "retained_messages": messages_to_dict(
                        [m for m in result.messages if m.id in originals]
                    ),
                    "effective_messages": messages_to_dict(result.messages),
                },
            )
        self.running_summary = result.running_summary
        self._effective = result.messages
        self._seen_ids = {m.id for m in archive}
        return result.messages


class PendingToolCompaction(StockCompaction):
    """Apply protection only after the normal provider conversation bridge."""

    name = "pending_tools"

    def protect(self, archive, effective):
        return preserve_pending_tools(archive, effective, self.settings.context_target_tokens)
