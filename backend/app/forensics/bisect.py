"""Find the first missed delivery of a fresh tool result in checkpoint order."""

import hashlib
import json
import re
from collections import defaultdict

from app.experiments.overhead import load_timeline, require


def fingerprint(text):
    require(isinstance(text, str), "Expected a serialized Voyage tool result")
    return hashlib.sha256(text.encode()).hexdigest()


def tool_messages(request):
    found = {}
    for message in request["content"]["messages"]:
        if message["type"] == "tool":
            data = message["data"]
            key = data["tool_call_id"]
            require(key and key not in found, "Ambiguous tool call ID in request")
            found[key] = fingerprint(data["content"])
    return found


def page_evidence(body, messages):
    page = json.loads(body)
    ids = [item["id"] for item in page["items"]]
    require(len(ids) == len(set(ids)), "Duplicate page listing")
    visible = json.dumps(
        [[m["data"]["content"], m["data"].get("tool_calls", [])] for m in messages],
        ensure_ascii=False,
    )
    return {
        "rows": len(ids),
        "literal_ids_in_executor": sum(
            bool(re.search(r"(?<![\w:-])" + re.escape(key) + r"(?![\w-])", visible)) for key in ids
        ),
    }


def scan_deliveries(timeline, boundaries):
    """A tool's observation window starts after its producing executor call.

    Only the next executed request determines initial delivery. Older observations
    remain open until an executor actually receives the same tool payload.
    """
    events = {b["summarizer_call_id"]: b for b in boundaries}
    pending, observations = [], []
    waiting = defaultdict(list)
    produced = {}
    seen_payloads = set()
    boundary = None
    summary_tools = {}
    for request, actions in timeline:
        received = tool_messages(request)
        if request["role"] == "summarizer":
            require(boundary is None, "Ambiguous intervening compactions")
            boundary = events[request["call_id"]]
            summary_tools = received
            continue

        checkpoint = request["checkpoint_id"]
        if boundary:
            # A budget pause can fall between summarization and the first executor.
            # Only the validated continuation of that exact snapshot may bridge it.
            resumed = (
                boundary.get("run_id") is not None
                and boundary["run_id"] != request["run_id"]
                and boundary["checkpoint_id"] == request.get("parent_checkpoint_id")
            )
            require(
                boundary["checkpoint_id"] == checkpoint or resumed, "Compaction checkpoint mismatch"
            )
        visible = set()
        for call_id, digest in received.items():
            require(call_id in produced, "Unlinked or future executor tool result")
            name, original = produced[call_id]
            require(digest == original, "Executor tool content differs from execution record")
            key = (name, digest)
            visible.add(key)
            for gap in waiting.pop(key, []):
                gap["recovery"] = {
                    "checkpoint_id": checkpoint,
                    "run_id": request["run_id"],
                    "trace_id": request["trace_id"],
                    "tool_call_id": call_id,
                    "same_call": call_id == gap["tool_call_id"],
                }

        for call, result, previous in pending:
            cid = call["id"]
            name, digest = produced[cid]
            key = (name, digest)
            delivery = "intact" if cid in received else "absent"
            if cid not in received and key in visible:
                delivery = "equal_copy"
            if not boundary:
                summary_state = "no_compaction"
            elif cid not in summary_tools:
                summary_state = "absent"
            else:
                summary_state = "intact" if summary_tools[cid] == digest else "changed"

            row = {
                "tool": name,
                "tool_call_id": cid,
                "tool_status": result["status"],
                "result_sha256": digest,
                "result_bytes": len(result["content"].encode()),
                "previous_checkpoint_id": previous["checkpoint_id"],
                "previous_run_id": previous["run_id"],
                "checkpoint_id": checkpoint,
                "run_id": request["run_id"],
                "trace_id": request["trace_id"],
                "turn": previous["turn"],
                "compaction": boundary,
                "summarizer_input": summary_state,
                "executor_input": delivery,
                "previously_delivered_payload": key in seen_payloads,
                "next_tool_names": [a[0]["name"] for a in actions],
                "recovery": None,
            }
            if name == "search_accommodations" and result["status"] == "success":
                row["page"] = page_evidence(result["content"], request["content"]["messages"])
            observations.append(row)
            if key not in visible:
                waiting[key].append(row)
        seen_payloads.update(visible)
        pending = actions
        for call, result, ref in actions:
            cid = call["id"]
            require(cid and cid not in produced, "Reused tool call identity")
            require(ref["checkpoint_id"] == checkpoint, "Tool source checkpoint mismatch")
            produced[cid] = (call["name"], fingerprint(result["content"]))
        boundary, summary_tools = None, {}
    return observations, len(pending)


def bisect_report(database, root, run_id, continuation=None, execution_kind="live", *, replay=None):
    ids, result, ledger, boundaries, timeline = load_timeline(
        database, root, run_id, continuation, execution_kind
    )
    observations, unobserved = scan_deliveries(timeline, boundaries)
    gaps = [r for r in observations if r["executor_input"] == "absent"]
    first = gaps[0] if gaps else None
    summary = {
        "executor_requests": sum(req["role"] == "executor" for req, _ in timeline),
        "results_checked": len(observations),
        "without_next_executor": unobserved,
        "missing_at_next_executor": len(gaps),
        "missing_across_compaction": sum(g["compaction"] is not None for g in gaps),
        "later_received_identical_content": sum(bool(g["recovery"]) for g in gaps),
        "first_gap_checkpoint_id": first["checkpoint_id"] if first else None,
    }
    report = {
        "schema_version": 1,
        "scope": "tool_result_delivery",
        "execution_kind": execution_kind,
        "run_ids": ids,
        "trajectory_status": result["status"],
        "summary": summary,
        "observations": observations,
        "replay": None,
        "issues": [],
        "limits": [
            "A gap means the next executor input lacked the exact tool result. A summary may preserve its meaning.",
            "Recovery requires identical content from the same tool in a later executor input.",
            "A single replay cannot establish causation, net savings or persistent constraint loss.",
        ],
    }
    if replay:
        from app.forensics.replay import verify_replay

        comparison = verify_replay(database, root, run_id, replay, execution_kind, gaps)
        source = ledger[comparison["source_call_id"]]
        comparison["original_usage"] = {
            "input_tokens": source["input_tokens"],
            "output_tokens": source["output_tokens"],
            "estimated_usd": source["actual_estimate_usd"],
        }
        report["replay"] = comparison
    return report


def markdown_report(report):
    s = report["summary"]
    gaps = [r for r in report["observations"] if r["executor_input"] == "absent"]
    lines = [
        "# Memory Bisect · Tool result delivery",
        "",
        f"Recorded path ({report['execution_kind']} source) · "
        + " → ".join(f"`{rid}`" for rid in report["run_ids"]),
        "",
        f"Across {s['executor_requests']} executor requests, **{len(gaps)} of {s['results_checked']} "
        f"tool results** were absent from the next request. "
        f"Identical content resurfaced for {s['later_received_identical_content']} of these. ",
    ]
    if s["without_next_executor"]:
        lines.append(
            f"Excluded {s['without_next_executor']} result(s) awaiting an executor request."
        )
    if gaps:
        first = gaps[0]
        lines += [
            "",
            "## First observed gap",
            "",
            f"Turn {first['turn']} · `{first['previous_checkpoint_id']}` → `{first['checkpoint_id']}`",
            "",
            f"1. `{first['tool']}` returned {first['result_bytes']:,} bytes.",
        ]
        if event := first["compaction"]:
            lines.append(
                f"2. Compaction {event['index']} used `{event['model']}`. "
                f"Tool result in summarizer input — **{first['summarizer_input']}**. "
                f"Working messages went from about {event['before_approx']:,} to {event['after_approx']:,} tokens. "
                f"Summary output was {event['output_tokens']} tokens (`{event['stop_reason']}`)."
            )
        else:
            lines.append("2. No intervening compaction was recorded.")
        lines.append("3. The next executor request lacked the original tool result.")
        if page := first.get("page"):
            lines[-1] += (
                f" It contained {page['literal_ids_in_executor']} of {page['rows']} literal listing IDs."
            )
        lines.append(
            "4. Next tool proposals — " + (", ".join(first["next_tool_names"]) or "none") + "."
        )
        if recovery := first["recovery"]:
            lines.append(
                f"5. An executor received identical content at `{recovery['checkpoint_id']}`."
            )
        lines += [
            "",
            f"Source trace `{first['trace_id']}`",
            "",
            "## All observed gaps",
            "",
            "| Turn | Next checkpoint | Tool | Summarizer input | Seen earlier | Reappeared at |",
            "|---:|---|---|---|---|---|",
        ]
        for gap in gaps:
            recovered = gap["recovery"]
            lines.append(
                f"| {gap['turn']} | `{gap['checkpoint_id'][:8]}` | `{gap['tool']}` | "
                f"{gap['summarizer_input']} | {'yes' if gap['previously_delivered_payload'] else 'no'} | "
                f"{recovered['checkpoint_id'][:8] if recovered else 'unobserved'} |"
            )
    if replay := report["replay"]:
        original = replay["original_usage"]
        historical = replay["historical_proposal"].replace("_", " ")
        decision = replay["replay_proposal"].replace("_", " ")
        lines += [
            "",
            "## Separate recorded replay",
            "",
            f"At `{replay['source_checkpoint_id']}`, the replay restored the search call and "
            f"all {replay['restored_rows']} rows. Tool execution was disabled.",
            "",
            "| Next decision | Proposal | Input tokens | Output tokens | Estimated cost |",
            "|---|---|---:|---:|---:|",
            f"| Original | {historical} | {original['input_tokens']:,} | "
            f"{original['output_tokens']:,} | ${original['estimated_usd']} |",
            f"| Replay | {decision} | {replay['input_tokens']:,} | "
            f"{replay['output_tokens']:,} | ${replay['estimated_usd']} |",
            "",
            f"Replay trace `{replay['trace_id']}`",
        ]
    lines += ["", "## Interpretation", "", *["- " + item for item in report["limits"]]]
    return "\n".join(lines) + "\n"
