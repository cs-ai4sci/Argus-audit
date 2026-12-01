"""
Entity Agent — Phase 2: canonicalize scientific entities.

Analogy: The AI Scientist's literature search + code setup phase,
where the system builds a normalized knowledge base before experimentation.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import pandas as pd

from ..core.agent import BaseAgent, AgentContext
from ..models.schema import EntityRegistry, EntityRecord
from ..tools.sequence import SequenceAligner, SequenceClusterer
from ..tools.reaction import SubstrateNormalizer, ReactionSimilarity
from ..tools.literature import SourceOverlapDetector


class EntityAgent(BaseAgent):
    """
    Canonicalizes scientific entities across the dataset.

    Responsibilities:
    1. Enzyme normalization: names → UniProt ID, sequence clustering
    2. Substrate normalization: names → PubChem CID / canonical SMILES
    3. Reaction normalization: SMARTS canonicalization
    4. Source deduplication: DOI normalization, database overlap detection
    5. Assay context grouping
    """

    def __init__(self, **kwargs):
        super().__init__(
            name="EntityAgent",
            description=(
                "You are a scientific entity normalization specialist. Your job is to "
                "resolve synonyms, canonicalize identifiers, and cluster similar entities "
                "so that downstream leakage detection can operate on clean, deduplicated data."
            ),
            **kwargs,
        )
        self._aligner = SequenceAligner(
            identity_threshold=self.config.get("audit", {}).get("sequence_identity_threshold", 0.70),
            coverage_threshold=self.config.get("audit", {}).get("sequence_coverage_threshold", 0.80),
        )
        self._clusterer = SequenceClusterer(aligner=self._aligner)
        self._substrate_normalizer = SubstrateNormalizer()
        self._reaction_sim = ReactionSimilarity()
        self._source_detector = SourceOverlapDetector()

    async def run(self, ctx: AgentContext) -> EntityRegistry:
        """Phase 2: build EntityRegistry from dataset and TaskSchema."""
        schema = ctx.task_schema
        if schema is None:
            raise ValueError("TaskSchema must be set in context before EntityAgent runs.")

        df = pd.read_csv(ctx.dataset_path) if ctx.dataset_path else pd.DataFrame()
        registry = EntityRegistry()

        for group in schema.entity_groups:
            etype = group.entity_type
            key_field = group.key_field
            aux_fields = group.auxiliary_fields

            if etype == "enzyme":
                self._canonicalize_enzymes(df, key_field, aux_fields, registry)
            elif etype == "substrate":
                self._canonicalize_substrates(df, key_field, aux_fields, registry)
            elif etype == "reaction":
                self._canonicalize_reactions(df, key_field, aux_fields, registry)
            elif etype == "source":
                self._canonicalize_sources(df, key_field, aux_fields, registry)
            elif etype == "assay":
                self._canonicalize_assays(df, key_field, aux_fields, registry)
            else:
                self._canonicalize_generic(df, key_field, aux_fields, etype, registry)

        # Sequence clustering (cross-cutting concern)
        clustering_enabled = ctx.config.get("audit", {}).get("enable_sequence_clustering", True)
        if type(clustering_enabled) is not bool:
            raise ValueError("enable_sequence_clustering must be a boolean")
        if not clustering_enabled:
            ctx.metadata["sequence_clustering"] = {"status":"disabled", "reason":"Explicit configuration; homology coverage is unavailable."}
        elif "sequence" not in df.columns:
            ctx.metadata["sequence_clustering"] = {"status":"unavailable", "reason":"No sequence column."}
        if "sequence" in df.columns and clustering_enabled:
            seq_map = dict(zip(df.index.astype(str), df["sequence"].astype(str)))
            clusters = self._clusterer.cluster(seq_map)
            ctx.metadata["sequence_clustering"] = {"status":"executed", "method":"greedy_global_identity", "clusters":len(clusters)}
            for cluster_id, member_ids in enumerate(clusters):
                for mid in member_ids:
                    # Add cluster info to existing enzyme entities
                    for eid in registry.entities.get("enzyme", {}):
                        rec = registry.entities["enzyme"][eid]
                        if int(mid) in rec.dataset_indices:
                            rec.properties["sequence_cluster"] = f"cluster_{cluster_id}"

        ctx.entity_registry = registry
        self._log_action("entity_registry_ready", {
            "entity_types": registry.entity_types,
            "total_entities": sum(len(e) for e in registry.entities.values()),
        })
        return registry

    # ---- per-type canonicalization ----

    def _canonicalize_enzymes(
        self, df: pd.DataFrame, key_field: str, aux_fields: list[str],
        registry: EntityRegistry,
    ) -> None:
        """Canonicalize enzyme entities."""
        for idx, row in df.iterrows():
            name = str(row.get(key_field, f"enzyme_{idx}"))
            entity_id = self._make_id("enzyme", name)

            seq = ""
            for aux in aux_fields:
                if "seq" in aux.lower():
                    seq = str(row.get(aux, ""))
                    break

            rec = EntityRecord(
                entity_id=entity_id,
                entity_type="enzyme",
                canonical_name=name,
                aliases=[name],
                external_ids=self._extract_external_ids(row, ["uniprot", "ec_number", "ecnumber"]),
                properties={
                    "sequence": seq,
                    "sequence_length": len(seq) if seq else 0,
                    "organism": str(row.get("organism", "")),
                },
                dataset_indices=[int(idx)],
            )

            # Merge if enzyme already exists
            existing = registry.get("enzyme", entity_id)
            if existing:
                existing.dataset_indices.append(int(idx))
                if seq and not existing.properties.get("sequence"):
                    existing.properties["sequence"] = seq
            else:
                registry.add(rec)

    def _canonicalize_substrates(
        self, df: pd.DataFrame, key_field: str, aux_fields: list[str],
        registry: EntityRegistry,
    ) -> None:
        """Canonicalize substrate entities."""
        for idx, row in df.iterrows():
            name = str(row.get(key_field, f"substrate_{idx}"))
            identifier_only = key_field.lower().endswith("_id") or key_field.lower() == "substrateid"
            norm = ({"canonical_name":name,"source":"provided_identifier","canonical_smiles":""}
                    if identifier_only else self._substrate_normalizer.normalize(name))
            canonical = norm.get("canonical_smiles") or norm.get("canonical_name", name)
            entity_id = self._make_id("substrate", canonical)

            rec = EntityRecord(
                entity_id=entity_id,
                entity_type="substrate",
                canonical_name=canonical,
                aliases=[name],
                external_ids=self._extract_external_ids(row, ["pubchem", "chebi"]),
                properties={"smiles": norm.get("canonical_smiles", ""), "source": norm.get("source", ""),
                            "identifier_only":identifier_only},
                dataset_indices=[int(idx)],
            )

            existing = registry.get("substrate", entity_id)
            if existing:
                existing.dataset_indices.append(int(idx))
                if name not in existing.aliases:
                    existing.aliases.append(name)
            else:
                registry.add(rec)

    def _canonicalize_reactions(
        self, df: pd.DataFrame, key_field: str, aux_fields: list[str],
        registry: EntityRegistry,
    ) -> None:
        """Canonicalize reaction entities."""
        for idx, row in df.iterrows():
            smarts = str(row.get(key_field, f"reaction_{idx}"))
            entity_id = self._make_id("reaction", smarts)

            rec = EntityRecord(
                entity_id=entity_id,
                entity_type="reaction",
                canonical_name=smarts[:80],
                aliases=[smarts],
                external_ids=self._extract_external_ids(row, ["ec_number", "ecnumber", "rhea"]),
                properties={"smarts": smarts},
                dataset_indices=[int(idx)],
            )

            existing = registry.get("reaction", entity_id)
            if existing:
                existing.dataset_indices.append(int(idx))
            else:
                registry.add(rec)

    def _canonicalize_sources(
        self, df: pd.DataFrame, key_field: str, aux_fields: list[str],
        registry: EntityRegistry,
    ) -> None:
        """Canonicalize source/literature entities."""
        for idx, row in df.iterrows():
            raw = str(row.get(key_field, f"source_{idx}"))
            doi = self._source_detector.normalize_doi(raw)
            entity_id = self._make_id("source", doi)

            rec = EntityRecord(
                entity_id=entity_id,
                entity_type="source",
                canonical_name=doi,
                aliases=[raw],
                external_ids={"doi": doi},
                properties={"raw_citation": raw},
                dataset_indices=[int(idx)],
            )

            existing = registry.get("source", entity_id)
            if existing:
                existing.dataset_indices.append(int(idx))
            else:
                registry.add(rec)

    def _canonicalize_assays(
        self, df: pd.DataFrame, key_field: str, aux_fields: list[str],
        registry: EntityRegistry,
    ) -> None:
        """Group assay contexts."""
        assay_fields = [key_field] + aux_fields
        for idx, row in df.iterrows():
            # Create a composite key from all assay-relevant fields
            assay_values = []
            for f in assay_fields:
                if f in df.columns:
                    assay_values.append(str(row[f]))
            composite = "|".join(assay_values)
            entity_id = self._make_id("assay", composite)

            rec = EntityRecord(
                entity_id=entity_id,
                entity_type="assay",
                canonical_name=f"assay_{entity_id[:8]}",
                aliases=[],
                external_ids={},
                properties={
                    f: str(row.get(f, ""))
                    for f in assay_fields if f in df.columns
                },
                dataset_indices=[int(idx)],
            )

            existing = registry.get("assay", entity_id)
            if existing:
                existing.dataset_indices.append(int(idx))
            else:
                registry.add(rec)

    def _canonicalize_generic(
        self, df: pd.DataFrame, key_field: str, aux_fields: list[str],
        etype: str, registry: EntityRegistry,
    ) -> None:
        """Generic canonicalization for unknown entity types."""
        for idx, row in df.iterrows():
            name = str(row.get(key_field, f"{etype}_{idx}"))
            entity_id = self._make_id(etype, name)
            rec = EntityRecord(
                entity_id=entity_id,
                entity_type=etype,
                canonical_name=name,
                aliases=[name],
                external_ids={},
                dataset_indices=[int(idx)],
            )
            existing = registry.get(etype, entity_id)
            if existing:
                existing.dataset_indices.append(int(idx))
            else:
                registry.add(rec)

    # ---- utilities ----

    @staticmethod
    def _make_id(entity_type: str, value: str) -> str:
        h = hashlib.md5(f"{entity_type}:{value}".encode()).hexdigest()[:12]
        return f"{entity_type}_{h}"

    @staticmethod
    def _extract_external_ids(row: pd.Series, keys: list[str]) -> dict[str, str]:
        result = {}
        for k in keys:
            for col in row.index:
                if k.lower() in col.lower() and pd.notna(row[col]):
                    result[k] = str(row[col])
                    break
        return result
