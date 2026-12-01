"""
Core data models for Argus: TaskSchema, EntityRegistry, and related types.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Field & Schema
# ---------------------------------------------------------------------------

class FieldRole(str, Enum):
    INPUT = "input"
    LABEL = "label"
    SPLIT = "split"
    SOURCE = "source"
    ENTITY = "entity"
    META = "meta"
    RISK = "risk"


class FieldSchema(BaseModel):
    """Description of a single column/field in the dataset."""
    name: str
    dtype: str = "string"
    role: FieldRole = FieldRole.META
    description: str = ""
    nullable: bool = True
    unique_values: Optional[int] = None
    entity_type: Optional[str] = None  # e.g. "enzyme", "substrate" for ENTITY fields


class EntityFieldGroup(BaseModel):
    """Group of fields that together describe one scientific entity type."""
    entity_type: str
    key_field: str                       # primary identifier field
    auxiliary_fields: list[str] = Field(default_factory=list)
    external_db: Optional[str] = None    # e.g. "UniProt", "PubChem"


class TaskSchema(BaseModel):
    """Structured understanding of a scientific ML benchmark dataset."""
    task_type: str
    description: str = ""
    fields: list[FieldSchema] = Field(default_factory=list)
    entity_groups: list[EntityFieldGroup] = Field(default_factory=list)
    split_field: Optional[str] = None
    label_fields: list[str] = Field(default_factory=list)
    source_fields: list[str] = Field(default_factory=list)
    risk_fields: list[str] = Field(default_factory=list)
    num_train: int = 0
    num_val: int = 0
    num_test: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Entity Registry
# ---------------------------------------------------------------------------

class EntityRecord(BaseModel):
    """A canonicalized scientific entity."""
    entity_id: str
    entity_type: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    external_ids: dict[str, str] = Field(default_factory=dict)  # db_name → id
    properties: dict[str, Any] = Field(default_factory=dict)
    dataset_indices: list[int] = Field(default_factory=list)    # rows in dataset


class EntityRegistry(BaseModel):
    """Collection of canonicalized entities indexed by type and ID."""
    entities: dict[str, dict[str, EntityRecord]] = Field(default_factory=dict)
    # entities[entity_type][entity_id] → EntityRecord

    def get(self, entity_type: str, entity_id: str) -> Optional[EntityRecord]:
        return self.entities.get(entity_type, {}).get(entity_id)

    def add(self, record: EntityRecord) -> None:
        self.entities.setdefault(record.entity_type, {})[record.entity_id] = record

    def list_by_type(self, entity_type: str) -> list[EntityRecord]:
        return list(self.entities.get(entity_type, {}).values())

    @property
    def entity_types(self) -> list[str]:
        return list(self.entities.keys())
