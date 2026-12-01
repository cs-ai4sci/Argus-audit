"""
Schema Agent — Phase 1: understand dataset structure and produce TaskSchema.

Analogy: The AI Scientist's Idea Generation phase, where the system
understands the task context and produces structured research directions.
"""

from __future__ import annotations

import pandas as pd

from ..core.agent import BaseAgent, AgentContext
from ..models.schema import TaskSchema, FieldSchema, FieldRole, EntityFieldGroup


class SchemaAgent(BaseAgent):
    """
    Analyzes a scientific ML dataset and produces a structured TaskSchema.

    This agent:
    1. Reads the dataset, README, and metadata
    2. Identifies input fields, label fields, split fields, source fields
    3. Groups entity-related fields (enzyme, substrate, reaction, etc.)
    4. Flags potential risk fields for downstream leakage auditing
    5. Outputs a structured TaskSchema consumed by all subsequent agents
    """

    def __init__(self, **kwargs):
        super().__init__(
            name="SchemaAgent",
            description=(
                "You are a scientific dataset schema analyst specializing in "
                "enzyme engineering and biochemical ML benchmarks. Your job is to "
                "understand a dataset's structure: identify what each column represents, "
                "which fields describe scientific entities, which fields are labels, "
                "and which fields may introduce leakage risks."
            ),
            **kwargs,
        )

    async def run(self, ctx: AgentContext) -> TaskSchema:
        """Phase 1: produce TaskSchema from the dataset."""
        df = pd.read_csv(ctx.dataset_path) if ctx.dataset_path else pd.DataFrame()

        # 1. Profile columns
        field_schemas = self._profile_fields(df)

        # 2. Infer entity groups
        entity_groups = self._infer_entity_groups(field_schemas)

        # 3. Use LLM for semantic understanding (if available)
        if self.llm is not None:
            llm_schema = await self._llm_schema_analysis(df, field_schemas)
            field_schemas = self._merge_llm_insights(field_schemas, llm_schema)
            entity_groups = llm_schema.get("entity_groups", entity_groups)

        # 4. Identify risk fields
        risk_fields = self._identify_risk_fields(field_schemas, entity_groups)

        schema = TaskSchema(
            task_type=ctx.config.get("domain", {}).get("task", "unknown"),
            description=ctx.metadata.get("description", ""),
            fields=[FieldSchema(**f) if isinstance(f, dict) else f for f in field_schemas],
            entity_groups=[EntityFieldGroup(**g) if isinstance(g, dict) else g for g in entity_groups],
            split_field=self._find_split_field(field_schemas),
            label_fields=[f["name"] for f in field_schemas if f.get("role") == FieldRole.LABEL.value],
            source_fields=[f["name"] for f in field_schemas if f.get("role") == FieldRole.SOURCE.value],
            risk_fields=risk_fields,
            num_train=int(df[df.get("split", "") == "train"].shape[0]) if "split" in df.columns else 0,
            num_val=int(df[df.get("split", "") == "val"].shape[0]) if "split" in df.columns else 0,
            num_test=int(df[df.get("split", "") == "test"].shape[0]) if "split" in df.columns else 0,
            metadata={"columns": list(df.columns), "dtypes": {c: str(t) for c, t in df.dtypes.items()}},
        )

        ctx.task_schema = schema
        self._log_action("schema_ready", {"num_fields": len(schema.fields), "num_entities": len(schema.entity_groups)})
        return schema

    def _profile_fields(self, df: pd.DataFrame) -> list[dict]:
        """Profile each column: name, dtype, nullability, unique values."""
        fields = []
        entity_patterns = {
            "enzyme": ["enzyme", "uniprot", "protein", "sequence", "ec_number", "ecnumber", "organism"],
            "substrate": ["substrate", "smiles", "ligand", "compound", "pubchem", "chebi"],
            "reaction": ["reaction", "smarts", "equation", "catalyzes"],
            "assay": ["ph", "temperature", "temp", "buffer", "assay", "method", "condition"],
            "source": ["doi", "reference", "source", "paper", "pubmed", "pmid", "literature"],
        }

        for col in df.columns:
            col_lower = col.lower()
            role = FieldRole.META
            entity_type = None

            for etype, patterns in entity_patterns.items():
                if any(p in col_lower for p in patterns):
                    if etype == "source":
                        role = FieldRole.SOURCE
                        entity_type = "source"
                    elif etype == "assay":
                        role = FieldRole.META
                        entity_type = "assay"
                    else:
                        role = FieldRole.ENTITY
                        entity_type = etype
                    break

            # Heuristic label detection
            if any(kw in col_lower for kw in ["kcat", "km", "kcat_km", "value", "activity",
                                                "fitness", "label", "target", "y_", "output"]):
                role = FieldRole.LABEL

            # Split detection
            if any(kw in col_lower for kw in ["split", "partition", "fold", "train_test"]):
                role = FieldRole.SPLIT

            fields.append({
                "name": col,
                "dtype": str(df[col].dtype),
                "role": role.value,
                "description": "",
                "nullable": bool(df[col].isnull().any()),
                "unique_values": int(df[col].nunique()),
                "entity_type": entity_type,
            })

        return fields

    def _infer_entity_groups(self, field_schemas: list[dict]) -> list[dict]:
        """Group entity fields by entity type."""
        groups: dict[str, dict] = {}
        for f in field_schemas:
            etype = f.get("entity_type")
            if etype is None:
                continue
            if etype not in groups:
                groups[etype] = {"entity_type": etype, "key_field": f["name"], "auxiliary_fields": []}
            else:
                # Use the field with fewer unique values as key (more likely an ID)
                current_key = groups[etype]["key_field"]
                current_uq = next(
                    (fs["unique_values"] for fs in field_schemas if fs["name"] == current_key), 0
                )
                if f.get("unique_values", 0) > (current_uq or 0) and f.get("unique_values", 0) > 10:
                    groups[etype]["auxiliary_fields"].append(current_key)
                    groups[etype]["key_field"] = f["name"]
                else:
                    groups[etype]["auxiliary_fields"].append(f["name"])

        # Map to external databases
        db_map = {
            "enzyme": "UniProt",
            "substrate": "PubChem",
            "reaction": "Rhea",
            "source": "CrossRef",
        }
        for etype, group in groups.items():
            group["external_db"] = db_map.get(etype)

        return list(groups.values())

    async def _llm_schema_analysis(self, df: pd.DataFrame, field_schemas: list[dict]) -> dict:
        """Use LLM to semantically understand the dataset."""
        sample_rows = df.head(5).to_string()
        columns_desc = "\n".join(
            f"- {f['name']} ({f['dtype']}, {f['unique_values']} unique, nullable={f['nullable']})"
            for f in field_schemas
        )

        prompt = f"""Analyze this scientific ML dataset:

Columns:
{columns_desc}

Sample rows:
{sample_rows}

Return a JSON object with:
1. "task_type": the ML task (e.g., enzyme_kinetic_parameter_prediction)
2. "field_roles": refine the role assignment for each field
3. "entity_groups": group fields into scientific entity types (enzyme, substrate, reaction, assay, source)
4. "risk_notes": potential leakage risk observations

Respond with ONLY the JSON object."""

        return await self._think_structured(prompt, {
            "task_type": "string",
            "field_roles": [{"name": "string", "role": "string", "reasoning": "string"}],
            "entity_groups": [{"entity_type": "string", "key_field": "string", "auxiliary_fields": ["string"]}],
            "risk_notes": ["string"],
        })

    def _merge_llm_insights(self, field_schemas: list[dict], llm_schema: dict) -> list[dict]:
        """Merge LLM semantic insights into field schemas."""
        role_map = {
            item["name"]: item["role"]
            for item in llm_schema.get("field_roles", [])
        }
        for f in field_schemas:
            if f["name"] in role_map:
                llm_role = role_map[f["name"]]
                # Only override if LLM has a more specific role
                if llm_role in ("input", "label", "source", "split"):
                    f["role"] = llm_role
        return field_schemas

    def _identify_risk_fields(
        self, field_schemas: list[dict], entity_groups: list[dict]
    ) -> list[str]:
        """Identify fields that could be sources of leakage."""
        risk_fields = []
        # Entity key fields are always risk fields
        for group in entity_groups:
            risk_fields.append(group["key_field"])
            risk_fields.extend(group.get("auxiliary_fields", []))

        # Sequence fields are high risk
        for f in field_schemas:
            name_lower = f["name"].lower()
            if any(kw in name_lower for kw in ["sequence", "seq", "smiles", "smarts"]):
                if f["name"] not in risk_fields:
                    risk_fields.append(f["name"])

        return list(set(risk_fields))

    @staticmethod
    def _find_split_field(field_schemas: list[dict]) -> str:
        for f in field_schemas:
            if f.get("role") == FieldRole.SPLIT.value:
                return f["name"]
        return ""
