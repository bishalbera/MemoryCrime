from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage

CONTINUATION = "Continue the current task using the conversation summary above."


def executor_context(messages):
    """Adapt a system-only summary to the provider without recovering archived rules."""
    if messages and all(isinstance(message, SystemMessage) for message in messages):
        continuation = HumanMessage(content=CONTINUATION, id=str(uuid4()))
        return [*messages, continuation], continuation.id
    return messages, None
