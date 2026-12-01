"""Leakage-aware split repair strategies."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .oracle import build_gold_leakage
from .schemas import RepairMetrics


@dataclass
class RepairStrategy:
    name: str
    fields: tuple[str, ...]
    mode: str = "group"

    @property
    def constraints(self) -> str:
        return "+".join(self.fields)


DEFAULT_REPAIR_STRATEGIES = [
    RepairStrategy("sequence_cluster_split", ("sequence_cluster",)),
    RepairStrategy("source_split", ("source_doi",)),
    RepairStrategy("campaign_split", ("campaign_id",)),
    RepairStrategy("assay_split", ("assay_id",)),
    RepairStrategy(
        "multi_constraint_component_split",
        ("sequence_cluster", "source_doi", "campaign_id", "assay_id", "label_pipeline_id"),
        mode="component",
    ),
]


def evaluate_repair_strategies(
    df: pd.DataFrame,
    original_gold_pairs: int,
    strategies: list[RepairStrategy] | None = None,
    test_ratio: float = 0.2,
    seed: int = 42,
    max_train_matches_per_test_type: int = 3,
    leakage_types: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Apply repair strategies and compute residual oracle leakage."""

    rows = []
    assignments_by_strategy: dict[str, pd.Series] = {}
    for strategy in strategies or DEFAULT_REPAIR_STRATEGIES:
        effective_fields = _informative_fields(df, strategy.fields)
        if not effective_fields:
            original_split = df["split"].copy() if "split" in df.columns else pd.Series("train", index=df.index)
            residual_gold = build_gold_leakage(
                df.assign(repaired_split=original_split),
                split_col="repaired_split",
                max_train_matches_per_test_type=max_train_matches_per_test_type,
                leakage_types=leakage_types,
            )
            metrics = RepairMetrics(
                strategy=strategy.name,
                original_gold_pairs=original_gold_pairs,
                residual_gold_pairs=len(residual_gold),
                leakage_reduction=round(1.0 - len(residual_gold) / max(original_gold_pairs, 1), 6),
                repair_score=0.0,
                train_records=int((original_split == "train").sum()),
                test_records=int((original_split == "test").sum()),
                test_ratio=round(float((original_split == "test").sum()) / max(len(df), 1), 6),
                data_preservation=1.0,
                label_shift=_label_shift(df.assign(repaired_split=original_split), split_col="repaired_split"),
                constraints=f"unusable:{strategy.constraints}",
            )
            rows.append(metrics.to_dict())
            assignments_by_strategy[strategy.name] = original_split
            continue

        effective_strategy = RepairStrategy(strategy.name, effective_fields, strategy.mode)
        repaired_split = repair_split(df, effective_strategy, test_ratio=test_ratio, seed=seed)
        repaired = df.copy()
        repaired["repaired_split"] = repaired_split
        residual_gold = build_gold_leakage(
            repaired,
            split_col="repaired_split",
            max_train_matches_per_test_type=max_train_matches_per_test_type,
            leakage_types=leakage_types,
        )
        label_shift = _label_shift(repaired, split_col="repaired_split")
        train_records = int((repaired_split == "train").sum())
        test_records = int((repaired_split == "test").sum())
        metrics = RepairMetrics(
            strategy=strategy.name,
            original_gold_pairs=original_gold_pairs,
            residual_gold_pairs=len(residual_gold),
            leakage_reduction=round(1.0 - len(residual_gold) / max(original_gold_pairs, 1), 6),
            repair_score=_repair_score(
                leakage_reduction=1.0 - len(residual_gold) / max(original_gold_pairs, 1),
                test_ratio=test_records / max(len(repaired), 1),
                label_shift=label_shift,
                target_test_ratio=test_ratio,
            ),
            train_records=train_records,
            test_records=test_records,
            test_ratio=round(test_records / max(len(repaired), 1), 6),
            data_preservation=1.0,
            label_shift=label_shift,
            constraints=effective_strategy.constraints,
        )
        rows.append(metrics.to_dict())
        assignments_by_strategy[strategy.name] = repaired_split

    return pd.DataFrame(rows).sort_values(
        ["repair_score", "leakage_reduction"], ascending=[False, False]
    ), assignments_by_strategy


def repair_split(
    df: pd.DataFrame,
    strategy: RepairStrategy,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> pd.Series:
    if strategy.mode == "component":
        groups = _component_groups(df, _informative_fields(df, strategy.fields))
    else:
        groups = _field_groups(df, _informative_fields(df, strategy.fields))
    return _assign_groups(df, groups, test_ratio=test_ratio, seed=seed)


def _field_groups(df: pd.DataFrame, fields: tuple[str, ...]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, row in df.iterrows():
        key = "||".join(str(row.get(field, "")) for field in fields)
        groups[key].append(int(idx))
    return groups


def _informative_fields(df: pd.DataFrame, fields: tuple[str, ...]) -> tuple[str, ...]:
    informative = []
    bad_values = {"", "nan", "none", "unknown", "assay_unknown", "source_unknown"}
    for field in fields:
        if field not in df.columns:
            continue
        values = df[field].astype(str).str.strip().str.lower()
        values = values[~values.isin(bad_values)]
        if values.nunique() > 1:
            informative.append(field)
    return tuple(informative)


def _component_groups(df: pd.DataFrame, fields: tuple[str, ...]) -> dict[str, list[int]]:
    parent = {int(i): int(i) for i in df.index}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for field in fields:
        if field not in df.columns:
            continue
        seen: dict[str, int] = {}
        for idx, value in df[field].astype(str).items():
            value = value.strip()
            if not value or value.lower() == "nan":
                continue
            if value in seen:
                union(int(idx), seen[value])
            else:
                seen[value] = int(idx)

    groups: dict[str, list[int]] = defaultdict(list)
    for idx in df.index:
        groups[f"component_{find(int(idx))}"].append(int(idx))
    return groups


def _assign_groups(
    df: pd.DataFrame,
    groups: dict[str, list[int]],
    test_ratio: float,
    seed: int,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    target_test = int(round(len(df) * test_ratio))
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))

    # Break ties deterministically but avoid always placing the largest semantic
    # group in test when sizes match.
    buckets: dict[int, list[tuple[str, list[int]]]] = defaultdict(list)
    for key, members in ordered:
        buckets[len(members)].append((key, members))
    shuffled_order = []
    for size in sorted(buckets.keys(), reverse=True):
        bucket = buckets[size]
        rng.shuffle(bucket)
        shuffled_order.extend(bucket)

    split = pd.Series("train", index=df.index, dtype="object")
    test_count = 0
    for _key, members in shuffled_order:
        if test_count + len(members) <= target_test:
            split.loc[members] = "test"
            test_count += len(members)
    if test_count == 0 and shuffled_order:
        # If every component is too large, choose the smallest component as a
        # diagnostic holdout rather than moving almost the entire dataset to test.
        _key, members = min(shuffled_order, key=lambda item: len(item[1]))
        split.loc[members] = "test"
    return split


def _label_shift(df: pd.DataFrame, split_col: str) -> float:
    if "log_kcat" not in df.columns:
        return 0.0
    train = df[df[split_col] == "train"]["log_kcat"].astype(float)
    test = df[df[split_col] == "test"]["log_kcat"].astype(float)
    if train.empty or test.empty:
        return 1.0
    pooled_std = float(df["log_kcat"].astype(float).std(ddof=0))
    if pooled_std == 0:
        return 0.0
    return round(abs(float(train.mean()) - float(test.mean())) / pooled_std, 6)


def _repair_score(
    leakage_reduction: float,
    test_ratio: float,
    label_shift: float,
    target_test_ratio: float,
) -> float:
    ratio_score = max(0.0, 1.0 - abs(test_ratio - target_test_ratio) / max(target_test_ratio, 1e-9))
    label_score = max(0.0, 1.0 - min(label_shift, 1.0))
    score = 0.60 * max(leakage_reduction, 0.0) + 0.25 * ratio_score + 0.15 * label_score
    if test_ratio < target_test_ratio * 0.5 or test_ratio > target_test_ratio * 1.5:
        score *= 0.25
    return round(score, 6)
