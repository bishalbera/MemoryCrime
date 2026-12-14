"""Compare executor inputs at fixed checkpoints without simulating subsequent turns."""

import json
from pathlib import Path

from langchain_core.messages import messages_from_dict
from langchain_core.messages.utils import count_tokens_approximately

from app.experiments.evidence import audit_episode
from app.experiments.reports import read_artifacts
from app.memory.pending import PendingToolsTooLarge, pending_group, preserve_pending_tools


def load_stock(folder: Path):
    audit = audit_episode(folder)
    issues = []
    records = read_artifacts(folder, issues)
    if issues:
        raise ValueError("Invalid source artifacts")
    (config,) = [r for r in records if r["category"] == "run_config"]
    (result,) = [r for r in records if r["category"] == "episode_result"]
    if config["strategy"] != "stock_compaction" or not audit["checkpoints"]:
        raise ValueError("Expected a captured stock compaction episode")
    # One unexecuted checkpoint is legitimate at the end of a budget-paused trip.
    paused = result["status"] == "budget_exhausted"
    if audit["issues"]:
        (failure,) = [r for r in records if r["category"] == "model_call_failure"]
        if (
            {i["code"] for i in audit["issues"]}
            != {
                "episode_incomplete",
                "model_call_failure_recorded",
                "checkpoint_executor_link_missing",
            }
            or not paused
            or failure["stage"] != "budget_reservation"
            or failure.get("call_id")
            or failure["checkpoint_id"] != audit["checkpoints"][-1]["checkpoint_id"]
            or audit["checkpoints"][-1]["executor_call_id"] is not None
        ):
            raise ValueError("Inconsistent or unsupported source episode")

    return audit, records, config, result


def compare_pending_tools(folder: Path):
    audit, records, config, result = load_stock(folder)
    return compare_checkpoints(folder, audit, records, config, result)


def compare_checkpoints(folder, audit, records, config, result):
    paused = result["status"] == "budget_exhausted"
    target = config["target_tokens"]
    snapshots = {r["checkpoint_id"]: r for r in records if r["category"] == "context_snapshot"}
    outputs = {r["checkpoint_id"]: r for r in records if r["category"] == "executor_output"}
    tools = {r["checkpoint_id"]: r for r in records if r["category"] == "tool_execution"}
    comparisons = []
    for point in audit["checkpoints"]:
        if point["executor_call_id"] is None:
            if not paused or point is not audit["checkpoints"][-1]:
                raise ValueError("Missing intermediate executor request")
            continue
        content = snapshots[point["checkpoint_id"]]["content"]
        parent = point["parent_checkpoint_id"]
        archive = content["archive"]
        if parent not in tools:
            if archive and archive[-1]["type"] == "tool":
                raise ValueError("Unlinked pending result")
            continue
        original = outputs[parent]["content"] + tools[parent]["content"]
        if archive[-len(original) :] != original:
            raise ValueError("Pending exchange differs from the recorded call and results")
        messages = messages_from_dict(archive)
        group = pending_group(messages)
        if not group or len(group) != len(original):
            raise ValueError("Unexpected pending exchange")
        stock = messages_from_dict(content["effective_messages"])
        before = count_tokens_approximately(stock)
        row = {
            "checkpoint_id": point["checkpoint_id"],
            "trace_id": point["trace_id"],
            "compaction_index": point["compaction_index"],
            "tools": [call["name"] for call in group[0].tool_calls],
            "stock_tokens_approx": before,
            "results": len(group) - 1,
        }
        try:
            candidate = preserve_pending_tools(messages, stock, target)
        except PendingToolsTooLarge:
            row.update(status="over_target", candidate_tokens_approx=None, added_tokens_approx=None)
        else:
            after = count_tokens_approximately(candidate)
            row.update(
                status="already_present" if candidate is stock else "restored",
                candidate_tokens_approx=after,
                added_tokens_approx=after - before,
            )
            if candidate is not stock:
                row["search_rows_restored"] = sum(
                    len(json.loads(m.content)["items"])
                    for m in group[1:]
                    if m.name == "search_accommodations" and m.status == "success"
                )
        comparisons.append(row)

    return {
        "scope": "offline_checkpoint_comparison",
        "source_run_id": folder.name,
        "source_execution_kind": audit["execution_kind"],
        "source_status": result["status"],
        "candidate_strategy": "pending_tools",
        "target_tokens": target,
        "skipped_unexecuted_checkpoints": int(paused),
        "groups_checked": len(comparisons),
        "already_present": sum(r["status"] == "already_present" for r in comparisons),
        "restored": sum(r["status"] == "restored" for r in comparisons),
        "over_target": sum(r["status"] == "over_target" for r in comparisons),
        "added_tokens_approx": sum(r["added_tokens_approx"] or 0 for r in comparisons),
        "checkpoints": comparisons,
        "limits": [
            "Each snapshot uses its original history and summary. No candidate trajectory was generated.",
            "Message estimates exclude tool schemas. No inference, tool execution or billing occurred.",
            "Availability does not establish that the model uses a result or avoids a repeat.",
        ],
    }
