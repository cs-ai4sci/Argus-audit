"""Explicit, caller-supplied generalization contracts for enzyme audit tasks."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class AuditPolicy(BaseModel):
    """A scoped operational definition, not a model-inferred scientific truth.

    Columns and split values refer to the original supplied CSV. An LLM may
    explain this policy but may not silently broaden its prohibited relations.
    """
    model_config = ConfigDict(extra='forbid', frozen=True)
    version: str = '1'
    policy_id: str
    generalization_target: str
    policy_source: str
    source_locations: list[str] = Field(default_factory=list)
    criterion: Literal['exact_key_exclusivity', 'sequence_identity_exclusivity', 'required_fields']
    columns: list[str] = Field(min_length=1)
    split_column: str = 'split'
    train_values: list[str] = Field(default_factory=lambda: ['train'])
    test_values: list[str] = Field(default_factory=lambda: ['test'])
    ignored_split_values: list[str] = Field(default_factory=lambda: ['val'])
    normalization: Literal['none', 'protein_sequence', 'doi'] = 'none'
    identity_threshold: float = Field(default=0.7, gt=0, le=1)
    coverage_threshold: float = Field(default=0.8, gt=0, le=1)
    max_pair_comparisons: int = Field(default=100000, gt=0)
    unknown_values: list[str] = Field(default_factory=lambda: ['', 'nan', 'none', 'null', 'unknown', 'source_unknown', 'assay_unknown'])
    allowed_overlap_description: str = ''

    @model_validator(mode='after')
    def consistent_scope(self):
        if any(not value.strip() for value in [self.policy_id,self.generalization_target,self.policy_source,*self.columns]):
            raise ValueError('Policy identifiers, source, target and columns must be nonempty')
        if len(set(self.columns)) != len(self.columns):
            raise ValueError('Policy columns must be unique')
        if not self.split_column.strip() or any(not isinstance(v,str) or not v.strip()
                for v in self.train_values+self.test_values+self.ignored_split_values):
            raise ValueError('Split column and declared split labels must not be blank')
        if self.criterion != 'required_fields' and self.split_column in self.columns:
            raise ValueError('A split-membership column cannot be part of a scientific exclusivity key')
        sides=[set(self.train_values),set(self.test_values),set(self.ignored_split_values)]
        if not sides[0] or not sides[1] or any(sides[i]&sides[j] for i in range(3) for j in range(i+1,3)):
            raise ValueError('Exposure, evaluation and ignored split values must be nonempty/disjoint')
        if self.criterion=='sequence_identity_exclusivity' and (len(self.columns)!=1 or self.normalization not in {'none','protein_sequence'}):
            raise ValueError('Sequence identity requires one sequence column and sequence-compatible normalization')
        if self.criterion=='required_fields' and self.normalization!='none':
            raise ValueError('Field readiness does not normalize scientific values')
        return self
