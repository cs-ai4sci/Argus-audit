"""
Literature and source provenance tools.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


class SourceOverlapDetector:
    """
    Detect overlapping sources between datasets or splits.
    Sources include DOIs, PubMed IDs, database identifiers.
    """

    def __init__(self) -> None:
        pass

    def normalize_doi(self, doi: str) -> str:
        """Normalize DOI to standard form."""
        doi = doi.strip().lower()
        # Remove URL prefixes
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
        doi = re.sub(r"^doi\s*:\s*", "", doi)
        # Remove whitespace
        doi = doi.strip()
        return doi

    def detect_overlap(
        self,
        train_sources: list[str],
        test_sources: list[str],
    ) -> dict[str, Any]:
        """
        Detect source overlap between train and test sets.
        Returns overlapping sources and affected record counts.
        """
        train_normalized = {self.normalize_doi(s) for s in train_sources if s}
        test_normalized = {self.normalize_doi(s) for s in test_sources if s}

        overlap = train_normalized & test_normalized
        return {
            "train_unique_sources": len(train_normalized),
            "test_unique_sources": len(test_normalized),
            "overlapping_sources": len(overlap),
            "overlap_ratio_train": (
                len(overlap) / len(train_normalized) if train_normalized else 0.0
            ),
            "overlap_ratio_test": (
                len(overlap) / len(test_normalized) if test_normalized else 0.0
            ),
            "overlapping_dois": list(overlap),
        }

    @staticmethod
    def detect_database_deduplication(
        records: list[dict[str, Any]],
        key_fields: Optional[list[str]] = None,
    ) -> list[list[int]]:
        """
        Detect records that may originate from the same source record
        but appear in different databases.
        """
        if key_fields is None:
            key_fields = ["sequence", "substrate", "reaction"]

        groups: dict[tuple, list[int]] = {}
        for i, record in enumerate(records):
            key = tuple(str(record.get(f, "")) for f in key_fields)
            groups.setdefault(key, []).append(i)

        # Return groups with more than one record
        return [indices for indices in groups.values() if len(indices) > 1]
