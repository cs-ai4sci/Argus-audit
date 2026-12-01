"""Fail-closed vote aggregation shared by both verification rounds."""
from __future__ import annotations

from typing import Any


def aggregate_votes(votes: list[Any], threshold: float = 0.5) -> dict[str, Any]:
    if not 0.5 <= threshold <= 1:
        raise ValueError("Voting threshold must be between 0.5 and 1")
    normalized = []
    for vote in votes:
        if not isinstance(vote, dict) or vote.get("verdict") not in {"confirmed", "clean", "uncertain"}:
            vote = {"verdict": "uncertain", "reasoning": "Missing, failed, or invalid verifier response."}
        normalized.append(vote)
    counts = {v: sum(x["verdict"] == v for x in normalized) for v in ("confirmed", "clean", "uncertain")}
    total = len(normalized)
    final = "uncertain"
    for verdict in ("confirmed", "clean"):
        if total and counts[verdict] > total / 2 and counts[verdict] / total >= threshold:
            final = verdict
            break
    return {"final_verdict": final, "votes": counts, "detail_votes": normalized}
