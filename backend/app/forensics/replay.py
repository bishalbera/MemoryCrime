"""Attach a completed replay only after checking its input, outcome and ledger."""

import re
import sqlite3
from contextlib import closing

from langchain_core.messages import messages_from_dict, messages_to_dict

from app.experiments.overhead import require
from app.experiments.replay import classify, prepare_replay
from app.experiments.reports import read_artifacts


def verify_replay(database, root, run_id, replay, kind, gaps):
    require(re.fullmatch(r"replay-[a-f0-9]{32}", replay), "Invalid replay ID")
    issues = []
    rows = read_artifacts(root / replay, issues)
    require(
        not issues
        and len(rows) == 5
        and all(r["execution_kind"] == kind and r["run_id"] == replay for r in rows),
        "Incomplete replay or wrong provenance",
    )
    by_category = {r["category"]: r for r in rows}
    result = by_category["replay_result"]
    cp = result["source_checkpoint_id"]
    require(
        result["source_run_id"] == run_id and any(g["checkpoint_id"] == cp for g in gaps),
        "Replay has no matching source gap",
    )
    plan, messages, tools, query = prepare_replay(root / run_id, cp)
    require(
        replay == "replay-" + plan["plan_sha256"][:32]
        and all(
            record[k] == v
            for record in (by_category["replay_config"], result)
            for k, v in plan.items()
        ),
        "Replay differs from reconstructed plan",
    )
    request, output = by_category["executor_input"], by_category["executor_output"]
    expected = {"messages": messages_to_dict(messages), "tools": tools}
    require(
        by_category["model_preparation"]["content"] == request["content"] == expected
        and request["call_id"] == output["call_id"]
        and all(
            r["checkpoint_id"] == cp
            and r["model"] == plan["model"]
            and r["trace_id"] == result["trace_id"]
            for r in (request, output)
        ),
        "Replay request mismatch",
    )
    (response,) = messages_from_dict(output["content"])
    status = classify(response, query, {t["name"] for t in tools})
    require(
        result["status"] == status
        and result["tools_executed"] == 0
        and result["proposed_tools"] == [c["name"] for c in response.tool_calls],
        "Replay decision mismatch",
    )
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        (call,) = conn.execute(
            "SELECT id,model,role,status,input_tokens,output_tokens,actual_estimate_usd "
            "FROM model_calls WHERE run_id=?",
            (replay,),
        ).fetchall()
    require(
        call[:6]
        == (
            request["call_id"],
            plan["model"],
            "executor",
            "reported_usage",
            output["usage"]["input_tokens"],
            output["usage"]["output_tokens"],
        )
        and call[6] == result["usage"]["estimated_or_reserved_usd"],
        "Replay ledger mismatch",
    )
    return {
        "run_id": replay,
        "source_call_id": plan["source_call_id"],
        "source_checkpoint_id": cp,
        "trace_id": result["trace_id"],
        "historical_proposal": plan["historical_proposal"],
        "replay_proposal": status,
        "restored_rows": plan["restored_rows"],
        "tools_executed": 0,
        "input_tokens": call[4],
        "output_tokens": call[5],
        "estimated_usd": call[6],
    }
