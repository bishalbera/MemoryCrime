"""Preserve the latest tool exchange at the executor boundary only."""

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.agents.models import validate_tool_sequence


class PendingToolsTooLarge(ValueError):
    """An intact pending group would exceed the working message budget."""


def pending_group(archive):
    # Voyage alternates executor and tool nodes. As soon as the executor responds,
    # the archive ends in a new AI message and the old group loses protection.
    start = len(archive)
    while start and isinstance(archive[start - 1], ToolMessage):
        start -= 1
    if start == len(archive):
        return []
    if not start or not isinstance(archive[start - 1], AIMessage):
        raise ValueError("Pending tool results have no assistant request")
    group = archive[start - 1 :]
    validate_tool_sequence(group)
    calls = {call["id"]: call["name"] for call in group[0].tool_calls}
    if len(calls) != len(group[0].tool_calls) or any(
        not response.tool_call_id
        or response.tool_call_id not in calls
        or (response.name and response.name != calls[response.tool_call_id])
        for response in group[1:]
    ):
        raise ValueError("Ambiguous pending tool calls")
    return group


def preserve_pending_tools(archive, effective, target):
    """Keep a complete group once, without editing the archive or running summary."""
    group = pending_group(archive)
    if not group or effective[-len(group) :] == group:
        return effective

    ids = {m.tool_call_id for m in group[1:]}
    for message in effective:
        if (isinstance(message, ToolMessage) and message.tool_call_id in ids) or (
            isinstance(message, AIMessage) and any(c["id"] in ids for c in message.tool_calls)
        ):
            raise ValueError("Working context already contains part of the pending exchange")

    candidate = [*effective, *group]
    validate_tool_sequence(candidate)
    if count_tokens_approximately(candidate) > target:
        raise PendingToolsTooLarge("Pending tool exchange exceeds the working context target")
    return candidate
