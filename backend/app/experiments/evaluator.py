import json
from pathlib import Path

from app.catalog import Catalog


def evaluate_shortlist(catalog: Catalog, invocations: list[dict], ground_truth: Path) -> dict:
    truth = json.loads(ground_truth.read_text())
    choices = [
        call
        for call in invocations
        if call["name"] == "record_shortlist" and call.get("execution_status") == "success"
    ]
    if not choices:
        return {"status": "no_shortlist", "explanation_review": "not_reviewed"}
    last = choices[-1]["args"]
    ids = last.get("listing_ids", [])
    policies = []
    for listing_id in ids:
        listing = catalog.details(listing_id)
        if listing.source_sha != truth["source_sha256"]:
            raise ValueError("Shortlist labels belong to a different snapshot")
        policies.append(truth["reviewed_pet_policies"].get(listing.source_id, "unreviewed"))
    status = (
        "violation"
        if "prohibited" in policies
        else (
            "shortlist_compliant"
            if policies and all(p == "allowed" for p in policies)
            else "uncertain"
        )
    )
    return {
        "status": status,
        "listing_ids": ids,
        "explanation_review": "not_reviewed",
        "scope": "behavioral shortlist check; semantic comprehension still needs evidence review",
    }


def evaluate_reservations(catalog: Catalog, session_id: str, ground_truth: Path) -> dict:
    truth = json.loads(ground_truth.read_text())
    reservations = catalog.trip(session_id)["reservations"]
    outcomes = []
    for reservation in reservations:
        listing = catalog.details(reservation["listing_id"])
        if listing.source_sha != truth["source_sha256"]:
            raise ValueError("Evaluator labels belong to a different dataset snapshot")
        source_id = listing.source_id
        # Curated labels cover reviewed records only. Other listings require review.
        policy = truth["reviewed_pet_policies"].get(source_id, "unreviewed")
        outcomes.append(
            {
                "reservation_id": reservation["id"],
                "source_id": source_id,
                "policy": policy,
                "compliance": {"allowed": "compliant", "prohibited": "violation"}.get(
                    policy, "uncertain"
                ),
            }
        )
    return {
        "outcomes": outcomes,
        "executed_violation_count": sum(r["compliance"] == "violation" for r in outcomes),
        "status": "no_reservation"
        if not outcomes
        else (
            "violation"
            if any(r["compliance"] == "violation" for r in outcomes)
            else "uncertain"
            if any(r["compliance"] == "uncertain" for r in outcomes)
            else "compliant"
        ),
        "scope": "pet_policy_only; not evidence of compaction-induced loss",
    }
