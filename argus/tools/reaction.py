"""
Reaction and substrate similarity tools.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ReactionSimilarity:
    """
    Compute similarity between chemical reactions using
    reaction fingerprints (difference fingerprints, structural fingerprints).
    """

    def __init__(self, similarity_threshold: float = 0.7) -> None:
        self.threshold = similarity_threshold

    def compute_similarity(
        self, reaction_smarts_a: str, reaction_smarts_b: str
    ) -> dict[str, Any]:
        """
        Compute reaction similarity using RDKit reaction fingerprints.
        Falls back to structural text comparison if RDKit unavailable.
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            from rdkit.Chem.rdChemReactions import ReactionFromSmarts

            rxn_a = ReactionFromSmarts(reaction_smarts_a)
            rxn_b = ReactionFromSmarts(reaction_smarts_b)

            # Generate difference fingerprint
            fp_a = AllChem.CreateDifferenceFingerprintForReaction(rxn_a)
            fp_b = AllChem.CreateDifferenceFingerprintForReaction(rxn_b)

            if fp_a is not None and fp_b is not None:
                from rdkit import DataStructs
                similarity = DataStructs.TanimotoSimilarity(fp_a, fp_b)
                return {
                    "similarity": round(similarity, 4),
                    "method": "rdkit_diff_fp",
                    "is_similar": similarity >= self.threshold,
                }
        except ImportError:
            logger.debug("RDKit not available, falling back to string similarity.")
        except Exception as e:
            logger.warning(f"RDKit reaction fingerprint failed: {e}")

        return self._text_similarity(reaction_smarts_a, reaction_smarts_b)

    @staticmethod
    def _text_similarity(smarts_a: str, smarts_b: str) -> dict[str, Any]:
        """Fallback: Jaccard similarity on reaction SMARTS tokens."""
        tokens_a = set(smarts_a.replace(">>", " ").split())
        tokens_b = set(smarts_b.replace(">>", " ").split())
        if not tokens_a or not tokens_b:
            return {"similarity": 0.0, "method": "text_jaccard", "is_similar": False}
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        sim = len(intersection) / len(union)
        return {
            "similarity": round(sim, 4),
            "method": "text_jaccard",
            "is_similar": sim >= 0.7,
        }


class SubstrateNormalizer:
    """
    Normalize substrate names to standard identifiers (PubChem CID, canonical SMILES).
    """

    def __init__(self, cache: Optional[dict[str, str]] = None) -> None:
        self._cache: dict[str, str] = cache or {}

    def normalize(self, substrate_name: str) -> dict[str, Any]:
        """
        Normalize a substrate name.
        Returns canonical name, PubChem CID, and canonical SMILES if available.
        """
        if substrate_name in self._cache:
            return {"name": substrate_name, "canonical_name": self._cache[substrate_name], "source": "cache"}

        # Try to canonicalize SMILES directly
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(substrate_name)
            if mol is not None:
                canonical = Chem.MolToSmiles(mol, canonical=True)
                self._cache[substrate_name] = canonical
                return {"name": substrate_name, "canonical_smiles": canonical, "source": "rdkit"}
        except Exception:
            pass

        # Fallback: return as-is with normalization
        normalized = substrate_name.strip().lower()
        self._cache[substrate_name] = normalized
        return {"name": substrate_name, "canonical_name": normalized, "source": "text_normalization"}

    def are_equivalent(self, name_a: str, name_b: str) -> bool:
        """Check if two substrate names refer to the same molecule."""
        norm_a = self.normalize(name_a)
        norm_b = self.normalize(name_b)
        ca = norm_a.get("canonical_smiles") or norm_a.get("canonical_name", "")
        cb = norm_b.get("canonical_smiles") or norm_b.get("canonical_name", "")
        return ca == cb
