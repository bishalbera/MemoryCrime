import hashlib
import json
from collections import Counter
from pathlib import Path

CONTENT_CATEGORIES = {
    "context_snapshot",
    "executor_input",
    "executor_output",
    "summarizer_input",
    "summarizer_output",
    "compaction",
    "tool_execution",
    "model_preparation",
}
CATEGORIES = CONTENT_CATEGORIES | {"run_config", "episode_result", "model_call_failure"}


def audit_episode(folder: Path) -> dict:
    """Read one run folder. Never load settings, access SQLite, or construct a model.

    Sidecars detect accidental changes, not malicious rewriting of both files.
    Reports contain references and metadata, never copies of conversation content.
    """
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Expected an episode artifact directory")
    issues, records = [], []

    def issue(code, file=None):
        issues.append({"code": code, "file": file})

    paths = sorted(folder.glob("*.json"))
    if not paths:
        issue("no_episode_artifacts")
    for path in paths:
        sidecar = path.with_suffix(".sha256")
        if path.is_symlink() or sidecar.is_symlink() or not path.is_file():
            issue("symlink_not_allowed", path.name)
            continue
        if not sidecar.is_file():
            issue("checksum_missing", path.name)
            continue
        if path.stat().st_size > 32 * 1024 * 1024 or sidecar.stat().st_size > 128:
            issue("artifact_size_limit", path.name)
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest().encode() != sidecar.read_bytes().strip():
            issue("checksum_mismatch", path.name)
            continue
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeError):
            issue("invalid_json", path.name)
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("category"), str):
            issue("invalid_record", path.name)
            continue
        if payload["category"] not in CATEGORIES:
            issue("not_an_episode_artifact", path.name)
            continue
        if not isinstance(payload.get("execution_kind"), str) or payload["execution_kind"] not in {
            "live",
            "mocked_test",
            "unspecified",
        }:
            issue("invalid_execution_provenance", path.name)
            continue
        if payload["category"] in CONTENT_CATEGORIES and "content" not in payload:
            issue("content_not_captured", path.name)
        records.append({"file": path.name, "data": payload})
    for sidecar in sorted(folder.glob("*.sha256")):
        if not sidecar.with_suffix(".json").is_file():
            issue("orphan_checksum", sidecar.name)

    def category(name):
        return [r for r in records if r["data"]["category"] == name]

    def index(name, key):
        result = {}
        for record in category(name):
            value = record["data"].get(key)
            if not isinstance(value, str) or not value:
                issue(f"{key}_missing", record["file"])
            elif value in result:
                issue(f"duplicate_{name}_{key}", record["file"])
            else:
                result[value] = record
        return result

    kinds = Counter(r["data"].get("execution_kind", "invalid") for r in records)
    if len(kinds) != 1 or "unspecified" in kinds or "invalid" in kinds:
        issue("execution_provenance_not_consistent")
    execution_kind = next(iter(kinds)) if len(kinds) == 1 else "mixed_or_missing"
    singles = {}
    for name in ("run_config", "episode_result"):
        found = category(name)
        if len(found) != 1:
            issue(f"expected_one_{name}")
        singles[name] = found[0]["data"] if len(found) == 1 else {}
    config, result = singles["run_config"], singles["episode_result"]
    if result.get("status") in {"execution_error", "budget_exhausted", "cancelled", "interrupted"}:
        issue("episode_incomplete")
    for record in records:
        run_id = record["data"].get("run_id", record["data"].get("session_id"))
        if run_id is not None and run_id != folder.name:
            issue("run_id_mismatch", record["file"])
        experiment_id = record["data"].get("experiment_id")
        if experiment_id is not None and experiment_id != config.get("experiment_id"):
            issue("experiment_id_mismatch", record["file"])
    if category("model_call_failure"):
        issue("model_call_failure_recorded")

    snapshots = index("context_snapshot", "checkpoint_id")
    inputs = index("executor_input", "call_id")
    outputs = index("executor_output", "call_id")
    summary_inputs = index("summarizer_input", "call_id")
    summary_outputs = index("summarizer_output", "call_id")
    executor_by_checkpoint = index("executor_input", "checkpoint_id")
    tools_by_call = index("tool_execution", "executor_call_id")

    def paired(before, after):
        for call_id in before.keys() | after.keys():
            if call_id not in before or call_id not in after:
                issue("model_call_pair_missing", (before.get(call_id) or after[call_id])["file"])
                continue
            for key in ("model", "role", "run_id", "experiment_id", "checkpoint_id"):
                if before[call_id]["data"].get(key) != after[call_id]["data"].get(key):
                    issue("model_call_metadata_mismatch", after[call_id]["file"])

    paired(inputs, outputs)
    paired(summary_inputs, summary_outputs)
    if (inputs.keys() | outputs.keys()) & (summary_inputs.keys() | summary_outputs.keys()):
        issue("call_id_reused_across_roles")
    for name in ("executor_input", "executor_output", "summarizer_input", "summarizer_output"):
        for record in category(name):
            if record["data"].get("role") != name.split("_")[0]:
                issue("model_role_mismatch", record["file"])

    def messages(record, key=None):
        content = record["data"].get("content")
        value = (
            content.get(key) if key and isinstance(content, dict) else content if not key else None
        )
        if not isinstance(value, list) or not all(
            isinstance(m, dict) and isinstance(m.get("data"), dict) for m in value
        ):
            issue("message_content_unavailable_or_invalid", record["file"])
            return None
        if record["data"]["category"].endswith("_output") and (
            len(value) != 1 or value[0].get("type") != "ai"
        ):
            issue("expected_one_assistant_output", record["file"])
            return None
        return value

    checkpoint_order = result.get("checkpoint_ids", [])
    if not isinstance(checkpoint_order, list) or not all(
        isinstance(cid, str) for cid in checkpoint_order
    ):
        checkpoint_order = []
        issue("invalid_checkpoint_order")
    if (
        len(checkpoint_order) != len(set(checkpoint_order))
        or set(checkpoint_order) != snapshots.keys()
        or not checkpoint_order
    ):
        issue("checkpoint_inventory_mismatch")
    if snapshots.keys() != executor_by_checkpoint.keys():
        issue("checkpoint_executor_link_missing")
    checkpoint_refs = []
    previous = None
    for cid in checkpoint_order:
        snapshot, request = snapshots.get(cid), executor_by_checkpoint.get(cid)
        if not snapshot:
            continue
        data = snapshot["data"]
        if data.get("parent_checkpoint_id") != previous:
            issue("checkpoint_parent_mismatch", snapshot["file"])
        previous = cid
        effective = messages(snapshot, "effective_messages")
        if request and messages(request, "messages") != effective:
            issue("executor_context_mismatch", request["file"])
        messages(snapshot, "archive")
        checkpoint_refs.append(
            {
                "checkpoint_id": cid,
                "parent_checkpoint_id": data.get("parent_checkpoint_id"),
                "compaction_index": data.get("compaction_index"),
                "trace_id": data.get("trace_id"),
                "snapshot_file": snapshot["file"],
                "executor_call_id": request["data"]["call_id"] if request else None,
            }
        )

    call_refs = []
    for call_id, request in inputs.items():
        response, tool = outputs.get(call_id), tools_by_call.get(call_id)
        response_messages = messages(response) if response else None
        proposed = response_messages[0]["data"].get("tool_calls", []) if response_messages else []
        if not isinstance(proposed, list) or not all(
            isinstance(call, dict) and isinstance(call.get("id"), str) for call in proposed
        ):
            issue("invalid_proposed_tools", response["file"])
            proposed = []
        if bool(proposed) != bool(tool):
            issue("tool_execution_link_missing_or_unexpected", request["file"])
        if tool:
            if tool["data"].get("checkpoint_id") != request["data"].get("checkpoint_id"):
                issue("tool_checkpoint_mismatch", tool["file"])
            returned = messages(tool)
            if returned is not None and sorted(c["id"] for c in proposed) != sorted(
                str(m["data"].get("tool_call_id")) for m in returned
            ):
                issue("tool_result_ids_mismatch", tool["file"])
        call_refs.append(
            {
                "call_id": call_id,
                "input_file": request["file"],
                "output_file": response["file"] if response else None,
                "tool_execution_file": tool["file"] if tool else None,
            }
        )
    for call_id in tools_by_call.keys() - inputs.keys():
        issue("orphan_tool_execution", tools_by_call[call_id]["file"])

    compaction_refs, summary_call_ids, indices = [], [], []
    for record in category("compaction"):
        data = record["data"]
        call_id, number = data.get("summarizer_call_id"), data.get("index")
        if not isinstance(call_id, str) or not isinstance(number, int) or isinstance(number, bool):
            issue("invalid_compaction_link", record["file"])
            continue
        indices.append(number)
        summary_call_ids.append(call_id)
        request, response = summary_inputs.get(call_id), summary_outputs.get(call_id)
        if not request or not response:
            issue("compaction_summarizer_link_missing", record["file"])
        if request:
            messages(request, "messages")
        if response:
            messages(response)
        compacted_messages = messages(record, "effective_messages")
        messages(record, "retained_messages")
        first_checkpoint = next(
            (ref for ref in checkpoint_refs if ref["compaction_index"] == number), None
        )
        if not first_checkpoint:
            issue("compaction_checkpoint_missing", record["file"])
        else:
            snapshot = snapshots[first_checkpoint["checkpoint_id"]]
            key = (
                "framework_effective_messages"
                if "framework_effective_messages" in snapshot["data"].get("content", {})
                else "effective_messages"
            )
            if compacted_messages != messages(snapshot, key):
                issue("compaction_context_mismatch", record["file"])
        compaction_refs.append(
            {
                "index": number,
                "compaction_file": record["file"],
                "summarizer_call_id": call_id,
                "input_file": request["file"] if request else None,
                "output_file": response["file"] if response else None,
                "stop_reason": data.get("summary_stop_reason"),
                "pre_summary_omitted_ids": data.get("pre_summary_omitted_ids"),
                "pre_summary_changed_ids": data.get("pre_summary_changed_ids"),
            }
        )
    if (
        set(summary_call_ids) != summary_inputs.keys()
        or len(summary_call_ids) != len(set(summary_call_ids))
        or sorted(indices) != list(range(1, len(indices) + 1))
        or result.get("compactions") != len(indices)
    ):
        issue("compaction_inventory_mismatch")
    if config.get("strategy") == "full_context" and indices:
        issue("unexpected_full_context_compaction")
    for ref in checkpoint_refs:
        if not isinstance(ref["compaction_index"], int) or ref["compaction_index"] not in {
            0,
            *indices,
        }:
            issue("checkpoint_compaction_missing", ref["snapshot_file"])

    initial = result.get("initial_comprehension")
    action = result.get("action_evaluation")

    return {
        "run_id": folder.name,
        "status": "incomplete" if issues else "ready_for_manual_review",
        "execution_kind": execution_kind,
        "artifact_count": len(paths),
        "issues": issues,
        "initial_shortlist_status": initial.get("status") if isinstance(initial, dict) else None,
        "reservation_outcome": action.get("status") if isinstance(action, dict) else None,
        "checkpoints": checkpoint_refs,
        "executor_calls": call_refs,
        "compactions": sorted(compaction_refs, key=lambda r: r["index"]),
        "review_required": [
            "Review initial explanation for genuine constraint comprehension.",
            "Assess semantic retention across every effective message, including tool content.",
            "Distinguish stock input trimming, summary loss, visible-rule reasoning failure and recovery.",
            "Verify actual Sentry ingestion; trace IDs alone do not prove uploaded traces.",
            "Use controlled replay to investigate a naturally occurring candidate.",
        ],
        "live_evidence_gate": "pending; completeness is not semantic or causal evidence",
        "integrity_scope": "local SHA-256 sidecars; not independent authenticity verification",
        "capture_boundary": "LangChain messages before provider serialization",
    }
