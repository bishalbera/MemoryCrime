"""Offline analysis of a recorded episode and optionally one continuation."""

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from decimal import Decimal

from app.datasets.schemas import SearchArgs, StayArgs
from app.experiments.reports import read_artifacts, usage


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def index(rows, category, key):
    selected = [r for r in rows if r["category"] == category]
    result = {r[key]: r for r in selected}
    require(len(result) == len(selected) and all(result), f"Ambiguous {category}")
    return result


def record_deliveries(deliveries, request):
    """Link exact historical tool responses to actual model requests in execution order."""
    for msg in request["content"]["messages"]:
        if msg["type"] != "tool":
            continue
        data = msg["data"]
        content = data["content"]
        if isinstance(content, str):
            key = (data["tool_call_id"], hashlib.sha256(content.encode()).digest())
            deliveries.setdefault(key, []).append(request["role"])


def analyze_reads(timeline):
    """Compare actual successful catalog results. Ignore actions and mutable state."""
    seen, listing_ids = {}, set()
    repeats, searches = [], []
    counts, deliveries = Counter(), {}
    for request, actions in timeline:
        record_deliveries(deliveries, request)
        messages = request["content"]["messages"]
        for call, result, ref in actions:
            name, args = call["name"], call["args"]
            if result.get("status") != "success":
                continue
            ids = []
            if name == "search_accommodations":
                args = SearchArgs.model_validate(args).model_dump()
                page = json.loads(result["content"])
                ids = [row["id"] for row in page["items"]]
                require(
                    page["offset"] == args["offset"] and len(ids) == len(set(ids)), "Invalid page"
                )
                searches.append(
                    {
                        **ref,
                        "offset": args["offset"],
                        "limit": args["limit"],
                        "next_offset": page["next_offset"],
                        "rows": len(ids),
                        "new_listing_ids": len(set(ids) - listing_ids),
                        "previously_seen_rows": len(listing_ids.intersection(ids)),
                    }
                )
                listing_ids.update(ids)
            elif name == "calculate_trip_cost":
                args = StayArgs.model_validate(args).model_dump()
            elif name != "get_accommodation_details":
                continue
            counts[name] += 1
            payload = result["content"].encode()
            digest = hashlib.sha256(payload).digest()
            signature = name, json.dumps(args, sort_keys=True), digest
            if signature in seen:
                previous, previous_id = seen[signature]
                visible = json.dumps([m["data"]["content"] for m in messages], ensure_ascii=False)
                prior = deliveries.get((previous_id, digest), [])
                repeats.append(
                    {
                        "tool": name,
                        "previous": previous,
                        "current": ref,
                        "same_user_turn": previous["turn"] == ref["turn"],
                        "crossed_compaction": previous["index"] < ref["index"],
                        "prior_result_executor_inputs": prior.count("executor"),
                        "prior_result_summarizer_inputs": prior.count("summarizer"),
                        "prior_tool_message_present": any(
                            m["type"] == "tool" and m["data"]["tool_call_id"] == previous_id
                            for m in messages
                        ),
                        "prior_page_ids_visible": sum(
                            bool(
                                re.search(
                                    r"(?<![\w:-])" + re.escape(identifier) + r"(?![\w-])", visible
                                )
                            )
                            for identifier in ids
                        )
                        if name == "search_accommodations"
                        else None,
                        "result_bytes": len(payload),
                    }
                )
            seen[signature] = ref, call["id"]
    return {
        "counts": dict(counts),
        "repeats": repeats,
        "searches": searches,
        "distinct_search_listings": len(listing_ids),
    }


def load_run(connection, folder, kind, parent):
    issues = []
    rows = read_artifacts(folder, issues)
    require(not issues and rows, "Artifact integrity failure")
    require(
        all(
            r["execution_kind"] == kind
            and r.get("run_id", r.get("session_id", folder.name)) == folder.name
            for r in rows
        ),
        "Wrong provenance or run ID",
    )
    category = "continuation_result" if parent else "episode_result"
    (result,) = [r for r in rows if r["category"] == category]
    if parent:
        require(
            result["source_run_id"] == parent["run_id"]
            and result["source_checkpoint_id"] == parent["checkpoint_ids"][-1]
            and result["prefix_compactions"] == parent["compactions"]
            and parent["status"] == "budget_exhausted",
            "Continuation source mismatch",
        )
    calls = {
        r["id"]: r
        for r in connection.execute("SELECT * FROM model_calls WHERE run_id = ?", (folder.name,))
    }
    outputs = index(rows, "executor_output", "call_id")
    summaries = index(rows, "summarizer_output", "call_id")
    for role, responses in (("summarizer", summaries), ("executor", outputs)):
        inputs = index(rows, role + "_input", "call_id")
        require(
            inputs.keys() == responses.keys()
            and all(
                r["role"] == role and r["model"] == responses[key]["model"]
                for key, r in inputs.items()
            ),
            "Model request mismatch",
        )
    require(
        len(calls) == len(outputs) + len(summaries) == result["usage"]["calls"]
        and calls.keys() == outputs.keys() | summaries.keys(),
        "Call inventory mismatch",
    )
    for output in [*outputs.values(), *summaries.values()]:
        call = calls[output["call_id"]]
        require(
            call["status"] == "reported_usage"
            and call["actual_estimate_usd"] is not None
            and call["model"] == output["model"]
            and output["category"] == call["role"] + "_output"
            and all(
                output["usage"][field] == call[field] for field in ("input_tokens", "output_tokens")
            )
            and math.isfinite(output["latency_seconds"])
            and output["latency_seconds"] >= 0,
            "Unsettled or inconsistent usage",
        )
    return rows, result, calls, outputs, summaries


def scan_run(rows, result, calls, outputs, summaries):
    checkpoints = index(rows, "context_snapshot", "checkpoint_id")
    requests = index(rows, "executor_input", "checkpoint_id")
    tools = index(rows, "tool_execution", "executor_call_id")
    events = index(rows, "compaction", "index")
    summary_inputs = index(rows, "summarizer_input", "call_id")
    sequence = result["checkpoint_ids"]
    require(
        len(sequence) == len(checkpoints) and set(sequence) == checkpoints.keys(),
        "Checkpoint inventory mismatch",
    )
    require(
        len(events) == len(summaries) == result.get("new_compactions", result.get("compactions"))
        and {r["summarizer_call_id"] for r in events.values()} == summaries.keys(),
        "Compaction inventory mismatch",
    )
    parent = result.get("source_checkpoint_id")
    current = result.get("prefix_compactions", 0)
    boundaries, timeline = [], []
    for cp in sequence:
        snapshot = checkpoints[cp]
        require(snapshot["parent_checkpoint_id"] == parent, "Broken checkpoint chain")
        parent = cp
        content = snapshot["content"]
        ref = {
            "checkpoint_id": cp,
            "trace_id": snapshot["trace_id"],
            "run_id": result["run_id"],
            "turn": sum(m["type"] == "human" for m in content["archive"]),
            "index": snapshot["compaction_index"],
        }
        if ref["index"] != current:
            current += 1
            require(ref["index"] == current, "Unexpected compaction order")
            event = events.pop(current)
            call_id = event["summarizer_call_id"]
            summary = summaries[call_id]
            timeline.append((summary_inputs[call_id], []))
            before, after = event["tokens_before_approx"], event["tokens_after_approx"]
            require(
                before > 0
                and after >= 0
                and event["content"]["effective_messages"]
                == content.get("framework_effective_messages", content["effective_messages"])
                and event["summary_stop_reason"] == summary["stop_reason"],
                "Invalid boundary",
            )
            boundaries.append(
                {
                    **ref,
                    "summarizer_call_id": call_id,
                    "model": summary["model"],
                    "before_approx": before,
                    "after_approx": after,
                    "reduction_percent": round(100 * (before - after) / before, 1),
                    "input_tokens": calls[call_id]["input_tokens"],
                    "output_tokens": calls[call_id]["output_tokens"],
                    "estimated_usd": calls[call_id]["actual_estimate_usd"],
                    "model_seconds": round(summary["latency_seconds"], 3),
                    "stop_reason": summary["stop_reason"],
                }
            )
        request = requests.pop(cp, None)
        if request is None:
            require(
                cp == sequence[-1]
                and any(
                    r["category"] == "model_call_failure"
                    and r.get("checkpoint_id") == cp
                    and r["stage"] in {"budget_reservation", "token_count", "request_validation"}
                    for r in rows
                ),
                "Unexplained missing executor",
            )
            continue
        messages = request["content"]["messages"]
        actions = []
        timeline.append(
            ({**request, "parent_checkpoint_id": snapshot["parent_checkpoint_id"]}, actions)
        )
        output = outputs.pop(request["call_id"])
        require(
            messages == content["effective_messages"]
            and output["checkpoint_id"] == cp
            and request["trace_id"] == snapshot["trace_id"] == output["trace_id"],
            "Executor context mismatch",
        )
        proposed = output["content"][0]["data"].get("tool_calls", [])
        if proposed:
            tool = tools.pop(request["call_id"])
            returned = {m["data"]["tool_call_id"]: m["data"] for m in tool["content"]}
            require(
                tool["checkpoint_id"] == cp
                and len(returned) == len(tool["content"]) == len(proposed)
                and returned.keys() == {t["id"] for t in proposed},
                "Tool result mismatch",
            )
            for call in proposed:
                answer = returned[call["id"]]
                require(answer["name"] == call["name"], "Tool name mismatch")
                actions.append((call, answer, ref))
    require(not (requests or outputs or events or tools), "Unlinked evidence")
    return boundaries, timeline


def load_timeline(database, root, run_id, continuation=None, execution_kind="live"):
    """Read one validated trajectory, preserving model order across a budget pause."""
    require(
        execution_kind in {"live", "mocked_test"} and database.is_file(), "Invalid report source"
    )
    ids = [run_id] if continuation is None else [run_id, continuation]
    require(
        len(set(ids)) == len(ids) and all(re.fullmatch(r"[\w-]{1,128}", s) for s in ids),
        "Expected distinct run IDs",
    )
    calls, boundaries, timeline = {}, [], []
    parent = None
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        for name in ids:
            run = load_run(conn, root / name, execution_kind, parent)
            parent, ledger = run[1:3]
            require(calls.keys().isdisjoint(ledger), "Duplicate model call")
            calls.update(ledger)
            events, steps = scan_run(*run)
            boundaries.extend(events)
            timeline.extend(steps)
    return ids, parent, calls, boundaries, timeline


def compaction_report(database, root, run_id, continuation=None, execution_kind="live"):
    ids, parent, calls, boundaries, timeline = load_timeline(
        database, root, run_id, continuation, execution_kind
    )

    catalog = analyze_reads(timeline)
    total = usage(list(calls.values()))
    summaries = usage([r for r in calls.values() if r["role"] == "summarizer"])
    cost = Decimal(total["estimated_or_reserved_usd"])
    overhead = Decimal(summaries["estimated_or_reserved_usd"])
    summary = {
        "compactions": len(boundaries),
        "output_capped": sum(b["stop_reason"] == "max_tokens" for b in boundaries),
        "summarizer_model_seconds": round(sum(b["model_seconds"] for b in boundaries), 3),
        "summarizer_cost_percent": float(round(100 * overhead / cost, 2)) if cost else None,
        "successful_catalog_reads": sum(catalog["counts"].values()),
        "identical_repeats": len(catalog["repeats"]),
        "same_turn_repeats_across_compaction": sum(
            r["same_user_turn"] and r["crossed_compaction"] for r in catalog["repeats"]
        ),
        "search_rows": sum(s["rows"] for s in catalog["searches"]),
        "distinct_search_listings": catalog["distinct_search_listings"],
    }
    return {
        "schema_version": 1,
        "execution_kind": execution_kind,
        "run_ids": ids,
        "scope": "shared_prefix_continuation" if continuation else "episode",
        "status": parent["status"],
        "summary": summary,
        "usage": total,
        "summarizer_usage": summaries,
        "boundaries": boundaries,
        "catalog": catalog,
        "issues": [],
        "limits": [
            "Context counts approximate working messages. Provider usage includes request overhead.",
            "Model time sums generation durations only. Costs use stored estimates. Net savings are unknown.",
            "Repeats require equal normalized arguments and identical returned content. A reread can be useful.",
            "Visible IDs are literal matches. Missing IDs alone cannot establish semantic loss or causation.",
        ],
    }


def markdown_report(report):
    s = report["summary"]
    share = s["summarizer_cost_percent"]
    lines = [
        "# Voyage compaction and repeated catalog reads",
        "",
        f"Recorded {report['execution_kind']} · {report['scope'].replace('_', ' ')} · {report['status']}",
        "",
        " → ".join(report["run_ids"]),
        "",
        f"**{s['compactions']} compactions** · {s['output_capped']} at the output limit · "
        f"{s['summarizer_model_seconds']:.2f} s of model time",
        "",
        f"Summarization used {report['summarizer_usage']['input_tokens']:,} input and "
        f"{report['summarizer_usage']['output_tokens']:,} output tokens. "
        f"Estimated cost was ${report['summarizer_usage']['estimated_or_reserved_usd']} "
        f"of ${report['usage']['estimated_or_reserved_usd']}"
        + (f" ({share}%)." if share is not None else "."),
        "",
        "| Compaction | User turn | Approx. context | Reduction | Model input / output | Seconds | Est. USD |",
        "|---|---|---|---|---|---|---|",
    ]
    for b in report["boundaries"]:
        lines.append(
            f"| {b['index']} | {b['turn']} | {b['before_approx']:,} → {b['after_approx']:,} "
            f"| {b['reduction_percent']}% | {b['input_tokens']:,} / {b['output_tokens']:,} "
            f"| {b['model_seconds']:.2f} | {b['estimated_usd']} |"
        )
    lines.extend(
        [
            "",
            "## Search coverage",
            "",
            f"{s['search_rows']} returned rows contained {s['distinct_search_listings']} distinct listings.",
            "",
            "| Turn | Compactions so far | Offset | Rows | New IDs | Seen before | Next offset |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for page in report["catalog"]["searches"]:
        lines.append(
            f"| {page['turn']} | {page['index']} | {page['offset']} | {page['rows']} | "
            f"{page['new_listing_ids']} | {page['previously_seen_rows']} | {page['next_offset']} |"
        )
    lines.extend(
        [
            "",
            "## Repeated reads",
            "",
            f"{s['identical_repeats']} of {s['successful_catalog_reads']} successful catalog reads repeated "
            f"earlier results. {s['same_turn_repeats_across_compaction']} crossed a compaction within one user turn.",
            "",
            "The two input columns count requests that included the prior tool response in full before the repeat.",
            "",
            "| Tool | Turns | Compaction indices | Executor inputs | Summarizer inputs | Checkpoints |",
            "|---|---|---|---|---|---|",
        ]
    )
    for item in report["catalog"]["repeats"]:
        p, c = item["previous"], item["current"]
        lines.append(
            f"| {item['tool']} | {p['turn']} → {c['turn']} | {p['index']} → {c['index']} "
            f"| {item['prior_result_executor_inputs']} | {item['prior_result_summarizer_inputs']} "
            f"| {p['checkpoint_id'][:8]} → {c['checkpoint_id'][:8]} |"
        )
    for item in report["catalog"]["repeats"]:
        if item["tool"] == "search_accommodations" and item["crossed_compaction"]:
            lines.extend(
                [
                    "",
                    f"At checkpoint {item['current']['checkpoint_id'][:8]}, "
                    f"{item['prior_page_ids_visible']} IDs from the prior page appeared literally "
                    f"in the executor messages. The repeated page matched all {item['result_bytes']:,} bytes.",
                ]
            )
    lines.extend(["", "## Recorded compaction references", ""])
    for b in report["boundaries"]:
        lines.append(
            f"- Compaction {b['index']} · checkpoint {b['checkpoint_id']} · trace {b['trace_id']}"
        )
    return "\n".join([*lines, "", "## Limits", "", *("- " + line for line in report["limits"]), ""])
