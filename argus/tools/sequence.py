"""
Sequence analysis tools: alignment, clustering, mutation validation.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class SequenceAligner:
    """
    Sequence alignment and identity computation.
    Uses Biopython pairwise2 for local/global alignment or a fast k-mer
    approximation for large-scale screening.
    """

    def __init__(
        self,
        identity_threshold: float = 0.70,
        coverage_threshold: float = 0.80,
        method: str = "biopython",
    ) -> None:
        self.identity_threshold = identity_threshold
        self.coverage_threshold = coverage_threshold
        self.method = method

    def compute_identity(self, seq_a: str, seq_b: str) -> dict[str, Any]:
        """Compute sequence identity between two protein sequences."""
        if not seq_a or not seq_b:
            return {"identity":0.0,"coverage":0.0,"aligned":False,"method":"empty_input"}
        try:
            from Bio.Align import PairwiseAligner
            aligner = PairwiseAligner()
            aligner.mode = "global"
            aligner.match_score = 2
            aligner.mismatch_score = -1
            aligner.open_gap_score = -2
            aligner.extend_gap_score = -0.5
            best = aligner.align(seq_a.upper(), seq_b.upper())[0]
            aligned_a, aligned_b = best[0], best[1]
            matches = sum(a == b and a != "-" for a,b in zip(aligned_a,aligned_b))
            paired = sum(a != "-" and b != "-" for a,b in zip(aligned_a,aligned_b))
            identity = matches / len(aligned_a)
            coverage = paired / max(len(seq_a),len(seq_b))
            return {
                "identity": round(identity, 4),
                "coverage": round(coverage, 4),
                "identity_exact": identity,
                "coverage_exact": coverage,
                "aligned": True,
                "score": best.score,
                "alignment_length": len(aligned_a),
                "method": "biopython_global",
            }
        except ImportError:
            return self._kmer_identity(seq_a, seq_b)

    def is_homologous(self, seq_a: str, seq_b: str) -> bool:
        """Check if two sequences exceed similarity thresholds."""
        result = self.compute_identity(seq_a, seq_b)
        if result.get("method") == "k-mer":
            raise RuntimeError("Biopython alignment is required for identity-threshold clustering; k-mer similarity is not sequence identity.")
        return (
            result["aligned"]
            and result.get("identity_exact",result["identity"]) >= self.identity_threshold
            and result.get("coverage_exact",result["coverage"]) >= self.coverage_threshold
        )

    def batch_compare(
        self, queries: list[tuple[str, str, str]]
    ) -> list[dict[str, Any]]:
        """
        Batch sequence comparison.
        queries: list of (id_a, seq_a, id_b, seq_b) tuples
        """
        results = []
        for q in queries:
            id_a, seq_a, id_b, seq_b = q[0], q[1], q[2], q[3]
            result = self.compute_identity(seq_a, seq_b)
            result.update({"id_a": id_a, "id_b": id_b})
            results.append(result)
        return results

    @staticmethod
    def _kmer_identity(seq_a: str, seq_b: str, k: int = 3) -> dict[str, Any]:
        """Fast k-mer based similarity (fallback without Biopython)."""
        def kmers(seq, k):
            return set(seq[i:i + k] for i in range(len(seq) - k + 1))
        ka = kmers(seq_a.upper(), k)
        kb = kmers(seq_b.upper(), k)
        if not ka or not kb:
            return {"identity": 0.0, "coverage": 0.0, "aligned": False}
        intersection = ka & kb
        identity = 2 * len(intersection) / (len(ka) + len(kb))
        return {
            "identity": round(identity, 4),
            "coverage": round(len(intersection) / max(len(ka), len(kb)), 4),
            "aligned": identity > 0,
            "method": "k-mer",
        }


class SequenceClusterer:
    """
    Cluster sequences by similarity (CD-HIT style greedy clustering).
    """

    def __init__(self, aligner: Optional[SequenceAligner] = None) -> None:
        self.aligner = aligner or SequenceAligner()

    def cluster(self, sequences: dict[str, str]) -> list[list[str]]:
        """
        Greedy sequence clustering.
        sequences: {id: sequence_string}
        Returns: list of clusters, each cluster is a list of IDs
        """
        items = sorted(sequences.items(), key=lambda x: len(x[1]), reverse=True)
        clusters: list[list[str]] = []
        representatives: list[str] = []

        for seq_id, seq in items:
            assigned = False
            for i, rep_seq in enumerate(representatives):
                if self.aligner.is_homologous(rep_seq, seq):
                    clusters[i].append(seq_id)
                    assigned = True
                    break
            if not assigned:
                clusters.append([seq_id])
                representatives.append(seq)

        return clusters


class MutationValidator:
    """
    Validate mutation annotations against wild-type sequences.
    Supports single-point (A55V), multi-point, insertion, deletion, truncation.
    """

    @staticmethod
    def parse_mutation(mutation_str: str) -> dict[str, Any]:
        """Parse a mutation string like 'A55V' or 'Ala55Val'."""
        import re
        # Single-point: A55V, Ala55Val
        match = re.match(
            r"([A-Za-z]{1,3})(\d+)([A-Za-z]{1,3})", mutation_str.strip()
        )
        if match:
            return {
                "type": "single_point",
                "wt_residue": match.group(1).upper(),
                "position": int(match.group(2)),
                "mut_residue": match.group(3).upper(),
                "raw": mutation_str,
            }
        # Multi-point: A55V/K120R
        if "/" in mutation_str:
            return {"type": "multi_point", "mutations": mutation_str.split("/"), "raw": mutation_str}
        # Deletion
        if "del" in mutation_str.lower():
            return {"type": "deletion", "raw": mutation_str}
        # Insertion
        if "ins" in mutation_str.lower():
            return {"type": "insertion", "raw": mutation_str}
        return {"type": "unknown", "raw": mutation_str}

    @staticmethod
    def validate(
        mutation_str: str, wildtype_seq: str, position_offset: int = 0
    ) -> dict[str, Any]:
        """
        Validate a mutation against the wild-type sequence.
        Returns: {valid, expected_residue, actual_residue, message}
        """
        parsed = MutationValidator.parse_mutation(mutation_str)
        if parsed["type"] != "single_point":
            return {
                "valid": False,
                "parsed": parsed,
                "message": f"Only single-point validation supported, got {parsed['type']}",
            }

        pos = parsed["position"] + position_offset - 1  # 0-indexed
        if pos < 0 or pos >= len(wildtype_seq):
            return {
                "valid": False,
                "parsed": parsed,
                "message": f"Position {parsed['position']} out of range (seq length {len(wildtype_seq)})",
            }

        expected = wildtype_seq[pos].upper()
        actual = parsed["wt_residue"].upper()
        # Expand 1-letter codes if needed
        aa3to1 = {
            "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
            "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
            "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
            "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
        }
        if len(actual) == 3:
            actual = aa3to1.get(actual, actual)

        valid = expected == actual
        return {
            "valid": valid,
            "parsed": parsed,
            "expected_at_position": expected,
            "stated_wt_residue": actual,
            "message": (
                "Mutation validated." if valid
                else f"Mismatch: expected {expected} at position {parsed['position']}, got {actual}"
            ),
        }
