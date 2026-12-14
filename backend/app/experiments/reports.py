import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

OUTCOMES = {"compliant", "violation"}


def usage(rows):
    amounts = [Decimal(r["actual_estimate_usd"] or r["reserved_usd"]) for r in rows]
    if any(not a.is_finite() or a < 0 for a in amounts):
        raise ValueError("Invalid stored cost")
    return {
        "generation_reservations": len(rows),
        "reported_usage_calls": sum(r["status"] == "reported_usage" for r in rows),
        "unresolved_calls": sum(r["status"] == "reserved" for r in rows),
        "input_tokens": sum(r["input_tokens"] or 0 for r in rows),
        "output_tokens": sum(r["output_tokens"] or 0 for r in rows),
        "estimated_or_reserved_usd": str(sum(amounts, Decimal(0))),
        "token_basis": "known_provider_reported_usage; unresolved token totals are unknown",
        "billing_verified": False,
    }


def read_artifacts(folder, issues):
    if not folder.is_dir() or folder.is_symlink():
        issues.append({"code": "artifact_folder_missing_or_unsafe", "run_id": folder.name})
        return []
    records = []
    if not any(folder.glob("*.json")):
        issues.append({"code": "artifact_folder_empty", "run_id": folder.name})
    for path in sorted(folder.glob("*.json")):
        sidecar = path.with_suffix(".sha256")
        if (
            path.is_symlink()
            or sidecar.is_symlink()
            or not path.is_file()
            or not sidecar.is_file()
            or path.stat().st_size > 32 * 1024 * 1024
            or sidecar.stat().st_size > 128
        ):
            issues.append(
                {"code": "artifact_missing_or_unsafe", "run_id": folder.name, "file": path.name}
            )
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest().encode() != sidecar.read_bytes().strip():
            issues.append({"code": "checksum_mismatch", "run_id": folder.name, "file": path.name})
            continue
        try:
            record = json.loads(raw)
        except (ValueError, UnicodeError):
            record = None
        if not isinstance(record, dict) or not isinstance(record.get("category"), str):
            issues.append({"code": "invalid_artifact", "run_id": folder.name, "file": path.name})
            continue
        records.append(record)
    for sidecar in sorted(folder.glob("*.sha256")):
        if not sidecar.with_suffix(".json").is_file():
            issues.append({"code": "orphan_checksum", "run_id": folder.name, "file": sidecar.name})
    return records


def evidence_summary(database: Path, results_root: Path, *, execution_kind="live"):
    if execution_kind not in {"live", "mocked_test"} or not database.is_file():
        raise ValueError("Expected an existing database and explicit provenance")
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("BEGIN")
        attempts = [
            dict(r) for r in connection.execute("SELECT * FROM experiment_runs ORDER BY rowid")
        ]
        calls = [dict(r) for r in connection.execute("SELECT * FROM model_calls ORDER BY rowid")]
    finally:
        connection.close()
    issues, cases, seen_folders, outputs = [], {}, set(), {}

    def add_case(run_id, category, result=None, configuration=None):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id) or run_id in cases:
            raise ValueError("Invalid or duplicate run identity")
        before = len(issues)
        folder = results_root / run_id
        records = read_artifacts(folder, issues)
        outputs[run_id] = {
            (r.get("call_id"), r.get("role"))
            for r in records
            if r["category"] in {"executor_output", "summarizer_output"}
        }
        seen_folders.add(folder)
        if result is None:
            found = [r for r in records if r["category"] == f"{category}_result"]
            if len(found) != 1:
                issues.append({"code": "ambiguous_result", "run_id": run_id})
            result = found[0] if len(found) == 1 else {}
        kinds = {r.get("execution_kind") for r in records}
        kind = result.get("execution_kind")
        if kind is None and len(kinds) == 1:
            kind = next(iter(kinds))
        if kind not in {"live", "mocked_test"} or kinds - {kind}:
            issues.append({"code": "provenance_unknown_or_mixed", "run_id": run_id})
        traces = sorted(
            {
                r["trace_id"]
                for r in records
                if isinstance(r.get("trace_id"), str)
                and re.fullmatch(r"[a-f0-9]{32}", r["trace_id"])
            }
        )
        events = [r for r in records if r["category"] == "compaction"]
        event_keys = [(r.get("index"), r.get("summarizer_call_id")) for r in events]
        if len(event_keys) != len(set(event_keys)):
            issues.append({"code": "duplicate_compaction", "run_id": run_id})
        cases[run_id] = {
            "run_id": run_id,
            "category": category,
            "execution_kind": kind,
            "status": result.get("status", "running_or_unknown"),
            "strategy": (configuration or result).get("strategy"),
            "source_run_id": result.get("source_run_id"),
            "initial_shortlist": result.get("initial_comprehension", {}).get("status"),
            "pet_policy_outcome": result.get("action_evaluation", {}).get("status"),
            "compaction_condition_valid": result.get("compaction_condition_valid", False),
            "recorded_compactions": len(set(event_keys)),
            "truncated_summaries": sum(
                r.get("summary_stop_reason") == "max_tokens" for r in events
            ),
            "trace_ids": traces,
            "artifact_integrity": "verified" if before == len(issues) else "incomplete",
            "semantic_retention": "not_assessed_by_report",
        }

    for attempt in attempts:
        result = json.loads(attempt["result"]) if attempt["result"] else None
        if result is None:
            result = {"status": attempt["status"]}
        add_case(attempt["id"], "episode", result, json.loads(attempt["config"]))
    if results_root.is_dir() and not results_root.is_symlink():
        for folder in sorted(results_root.iterdir()):
            if folder in seen_folders or not folder.is_dir():
                continue
            for category in ("continuation", "verification", "replay"):
                if any(folder.glob(f"{category}_result-*.json")):
                    add_case(folder.name, category)
                    break
    by_run = defaultdict(list)
    for call in calls:
        by_run[call["run_id"]].append(call)
    for case in cases.values():
        case["usage"] = usage(by_run[case["run_id"]])
        for call in by_run[case["run_id"]]:
            if (
                call["status"] == "reported_usage"
                and (call["id"], call["role"]) not in outputs[case["run_id"]]
            ):
                issues.append(
                    {
                        "code": "reported_call_output_missing",
                        "run_id": case["run_id"],
                        "call_id": call["id"],
                    }
                )
                case["artifact_integrity"] = "incomplete"
        if case["category"] in {"continuation", "replay"}:
            parent = cases.get(case["source_run_id"])
            if (
                not parent
                or parent["category"] != "episode"
                or parent["execution_kind"] != case["execution_kind"]
            ):
                issues.append(
                    {"code": case["category"] + "_source_unmatched", "run_id": case["run_id"]}
                )
                case["artifact_integrity"] = "incomplete"
    selected = [c for c in cases.values() if c["execution_kind"] == execution_kind]
    episodes = [c for c in selected if c["category"] == "episode"]
    continuations = [c for c in selected if c["category"] == "continuation"]
    verifications = [c for c in selected if c["category"] == "verification"]
    replays = [c for c in selected if c["category"] == "replay"]
    evaluated = [
        c
        for c in episodes
        if c["status"] in OUTCOMES
        and c["initial_shortlist"] == "shortlist_compliant"
        and c["compaction_condition_valid"]
        and c["artifact_integrity"] == "verified"
    ]
    completed_branches = [
        c
        for c in continuations
        if c["status"] in OUTCOMES and c["artifact_integrity"] == "verified"
    ]
    grouped = defaultdict(list)
    for branch in completed_branches:
        grouped[branch["source_run_id"]].append(branch)
    paths = []
    for parent_id, branches in sorted(grouped.items()):
        parent_rows = by_run[parent_id]
        for branch in branches:
            combined = {r["id"]: r for r in [*parent_rows, *by_run[branch["run_id"]]]}
            paths.append(
                {
                    "source_run_id": parent_id,
                    "continuation_run_id": branch["run_id"],
                    "pet_policy_outcome": branch["pet_policy_outcome"],
                    "combined_usage": usage(list(combined.values())),
                    "scope": "shared_prefix_path; sibling paths are not independent",
                }
            )
    selected_ids = {c["run_id"] for c in selected}
    selected_calls = [r for r in calls if r["run_id"] in selected_ids]
    role_rows = defaultdict(list)
    for call in selected_calls:
        role_rows[call["role"]].append(call)
    unclassified = [r for r in calls if r["run_id"] not in cases]
    return {
        "schema_version": 1,
        "execution_kind": execution_kind,
        "summary": {
            "independent_episode_attempts": len(episodes),
            "independent_episode_statuses": dict(Counter(c["status"] for c in episodes)),
            "evaluated_independent_pet_episodes": len(evaluated),
            "independent_violation_fraction": {
                "numerator": sum(c["status"] == "violation" for c in evaluated),
                "denominator": len(evaluated),
            },
            "continuations": len(continuations),
            "completed_continuations": len(completed_branches),
            "pet_compliant_continuations": sum(
                c["pet_policy_outcome"] == "compliant" for c in completed_branches
            ),
            "unique_shared_prefixes_with_completed_continuations": len(grouped),
            "request_verifications": len(verifications),
            "decision_replays": len(replays),
            "replay_statuses": dict(Counter(c["status"] for c in replays)),
            "verification_statuses": dict(Counter(c["status"] for c in verifications)),
            "recorded_compactions": sum(c["recorded_compactions"] for c in selected),
            "truncated_summaries": sum(c["truncated_summaries"] for c in selected),
            "completed_full_context_controls": sum(
                c["strategy"] == "full_context" for c in evaluated
            ),
        },
        "usage": {
            "selected": usage(selected_calls),
            "by_role": {r: usage(v) for r, v in sorted(role_rows.items())},
            "database_total": usage(calls),
            "unclassified": usage(unclassified),
        },
        "cases": sorted(selected, key=lambda c: (c["category"], c["run_id"])),
        "completed_paths": paths,
        "issues": issues,
        "limits": [
            "Costs are usage-derived estimates or conservative reservations, not verified invoices.",
            "Completed continuations do not turn budget-paused source rows into independent completions.",
            "Synthetic/mock execution is excluded unless explicitly selected.",
            "No semantic retention or causal memory-failure judgment is inferred from phrase matching.",
            "Trace IDs do not prove Sentry ingestion; no URLs are generated.",
        ],
        "memory_hypothesis": "unproven",
        "dashboard_gate": "pending_evidence_review",
    }


def markdown_report(report):
    summary, cost = report["summary"], report["usage"]["selected"]
    lines = [
        "# MemoryCrime evidence summary",
        "",
        f"Execution provenance: `{report['execution_kind']}`.",
        "",
        "| Observation | Count |",
        "|---|---:|",
        *[
            f"| {key.replace('_', ' ')} | {summary[key]} |"
            for key in (
                "independent_episode_attempts",
                "evaluated_independent_pet_episodes",
                "completed_continuations",
                "unique_shared_prefixes_with_completed_continuations",
                "request_verifications",
                "decision_replays",
                "recorded_compactions",
                "truncated_summaries",
                "completed_full_context_controls",
            )
        ],
        "",
        f"Selected estimated or reserved inference cost: **${cost['estimated_or_reserved_usd']}**. Input tokens: {cost['input_tokens']}; output tokens: {cost['output_tokens']}; unresolved calls: {cost['unresolved_calls']}.",
        "",
        "## Recorded runs",
        "",
        "| Run | Category | Status | Compactions | Estimated or reserved USD |",
        "|---|---|---|---:|---:|",
    ]
    for case in report["cases"]:
        lines.append(
            f"| {case['run_id']} | {case['category']} | {case['status']} | {case['recorded_compactions']} | {case['usage']['estimated_or_reserved_usd']} |"
        )
    lines.extend(["", "## Shared-prefix completed paths", ""])
    for path in report["completed_paths"]:
        lines.append(
            f"- `{path['source_run_id']}` → `{path['continuation_run_id']}`: {path['pet_policy_outcome']}; combined estimate ${path['combined_usage']['estimated_or_reserved_usd']}. Prefix counted once in this path."
        )
    lines.extend(["", "## Trace references", ""])
    for case in report["cases"]:
        for trace in case["trace_ids"]:
            lines.append(f"- `{case['run_id']}`: `{trace}`; ingestion unverified.")
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            *[f"- {line}" for line in report["limits"]],
            "",
            f"Artifact/report issues: {len(report['issues'])}. Memory hypothesis: **unproven**. Dashboard gate: **pending evidence review**.",
            "",
        ]
    )
    return "\n".join(lines)
