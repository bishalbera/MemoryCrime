# MemoryCrime

**The agent didn't hallucinate. It forgot the rules.**

Agent memory forensics for investigating what survives context compaction—and what gets lost.

## The problem

Long-running agents compress conversation history to manage context limits and inference costs. A summary can preserve the current task while losing a requirement established earlier.

Consider a travel-planning agent helping someone who is bringing their dog. The user requires pet-friendly accommodation. After several rounds of planning and a context summary, the agent might reserve a property that prohibits pets. The booking tool can succeed even though the agent has failed the user.

MemoryCrime investigates whether compaction contributed to that failure, where the requirement disappeared, and whether restoring it changes the decision.

## The approach

The project centers on a developer-focused investigation workflow:

- **Voyage** — a Claude-powered travel agent operating against historical accommodation data and simulated reservations.
- **MemoryCrime** — context checkpoints and constraint lineage connected to Sentry Agent Tracing.
- **Memory Bisect** — chronological inspection of checkpoints to locate the first observed memory regression.
- **MemoryGuard** — protected persistent requirements, evaluated against full context and ordinary summarization.

The intended workflow connects the original instruction, effective model context, compaction event, tool invocation and final outcome. Controlled replay tests whether missing information contributed to an incorrect action.

## Evidence first

The investigation uses existing accommodation records, real framework summarization and independently evaluated simulated actions. Memory loss is a hypothesis to test; results must distinguish it from reasoning errors, incomplete data and tool failures.

The pet-friendly scenario draws on [Boston Airbnb Open Data](https://www.kaggle.com/datasets/airbnb/boston), a historical dataset with explicit accommodation policies. Prices and listings are research inputs, and reservations are simulated.

Built around Python, LangGraph, LangMem, Anthropic Claude and Sentry Agent Tracing.
