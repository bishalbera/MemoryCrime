import json

import sentry_sdk
from langchain_core.messages import SystemMessage, messages_to_dict
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableLambda
from langmem.short_term import summarize_messages


class FullContext:
    name = "full_context"
    compactions = 0
    running_summary = None

    def prepare(self, archive, *, enabled=True):
        return archive


class StockCompaction:
    """Unmodified LangMem algorithm/prompts; observe its real summarizer input."""

    name = "stock_compaction"

    def __init__(self, settings, model, calls, artifacts, *, counter=count_tokens_approximately):
        if settings.summary_token_budget >= settings.context_target_tokens:
            raise ValueError("Summary budget must be smaller than target context")
        self.settings, self.model, self.calls, self.artifacts = settings, model, calls, artifacts
        self.counter = counter
        self.compactions = 0
        self.running_summary = None
        self.events = []
        self._effective = []
        self._seen_ids = set()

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
                response = self.calls.invoke(self.model, messages, role="summarizer")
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
