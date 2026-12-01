"""Synthetic gold benchmark construction for the Argus experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io_utils import ensure_dir, write_json, write_jsonl
from .oracle import build_gold_leakage


AMINO_ACIDS = np.array(list("ACDEFGHIKLMNPQRSTVWY"))


@dataclass
class SyntheticBenchmarkConfig:
    """Configuration for Argus-AuditBench-Synthetic."""

    n_records: int = 1000
    train_ratio: float = 0.8
    n_families: int = 20
    n_substrates: int = 10
    n_sources: int = 15
    n_assays: int = 8
    n_label_pipelines: int = 12
    seed: int = 42
    max_gold_train_matches_per_test_type: int = 3


def generate_synthetic_benchmark(
    output_dir: str | Path,
    config: SyntheticBenchmarkConfig | None = None,
) -> dict[str, Any]:
    """Generate CSV data, gold JSONL labels, and metadata.

    The benchmark intentionally separates clean holdout entities from leaky
    entities. Train records use the lower-index pools; most test records reuse
    those pools, while a smaller clean slice uses held-out families, sources,
    assays, substrates, and label pipelines.
    """

    cfg = config or SyntheticBenchmarkConfig()
    output = ensure_dir(output_dir)
    rng = np.random.default_rng(cfg.seed)

    n_train = int(cfg.n_records * cfg.train_ratio)
    n_test = cfg.n_records - n_train

    families = _build_families(cfg, rng)
    substrates = _build_substrates(cfg)
    sources = [f"10.4242/argus.paper.{i:03d}" for i in range(cfg.n_sources)]
    assays = _build_assays(cfg)
    label_pipelines = [f"label_pipeline_{i:02d}" for i in range(cfg.n_label_pipelines)]

    records: list[dict[str, Any]] = []
    for i in range(n_train):
        records.append(
            _make_record(
                idx=i,
                split="train",
                rng=rng,
                families=families[: max(1, cfg.n_families - 4)],
                substrates=substrates[: max(1, cfg.n_substrates - 2)],
                sources=sources[: max(1, cfg.n_sources - 3)],
                assays=assays[: max(1, cfg.n_assays - 2)],
                label_pipelines=label_pipelines[: max(1, cfg.n_label_pipelines - 3)],
            )
        )

    # Test records are split into explicit profiles. These profiles are not
    # used by the auditors; they only help us produce a predictable benchmark.
    exact_duplicate_count = max(1, int(n_test * 0.08))
    clean_count = max(1, int(n_test * 0.18))
    if exact_duplicate_count + clean_count > n_test:
        clean_count = max(0, n_test - exact_duplicate_count)
    leaky_count = n_test - exact_duplicate_count - clean_count

    duplicate_train_rows = rng.choice(n_train, size=exact_duplicate_count, replace=False)
    for j, train_idx in enumerate(duplicate_train_rows):
        copied = dict(records[int(train_idx)])
        copied["record_id"] = f"R{n_train + j:05d}"
        copied["split"] = "test"
        copied["synthetic_profile"] = "L1_seeded_exact_duplicate"
        copied["seed_train_record_id"] = records[int(train_idx)]["record_id"]
        records.append(copied)

    for j in range(leaky_count):
        idx = n_train + exact_duplicate_count + j
        records.append(
            _make_record(
                idx=idx,
                split="test",
                rng=rng,
                families=families[: max(1, cfg.n_families - 4)],
                substrates=substrates[: max(1, cfg.n_substrates - 2)],
                sources=sources[: max(1, cfg.n_sources - 3)],
                assays=assays[: max(1, cfg.n_assays - 2)],
                label_pipelines=label_pipelines[: max(1, cfg.n_label_pipelines - 3)],
                profile="leaky_mixed",
            )
        )

    for j in range(clean_count):
        idx = n_train + exact_duplicate_count + leaky_count + j
        records.append(
            _make_record(
                idx=idx,
                split="test",
                rng=rng,
                families=families[max(0, cfg.n_families - 4) :],
                substrates=substrates[max(0, cfg.n_substrates - 2) :],
                sources=sources[max(0, cfg.n_sources - 3) :],
                assays=assays[max(0, cfg.n_assays - 2) :],
                label_pipelines=label_pipelines[max(0, cfg.n_label_pipelines - 3) :],
                profile="clean_holdout",
            )
        )

    df = pd.DataFrame(records).sort_values("record_id").reset_index(drop=True)
    gold = build_gold_leakage(
        df,
        split_col="split",
        max_train_matches_per_test_type=cfg.max_gold_train_matches_per_test_type,
    )

    dataset_path = output / "argus_auditbench_synthetic.csv"
    gold_path = output / "argus_auditbench_gold.jsonl"
    metadata_path = output / "argus_auditbench_metadata.json"

    df.to_csv(dataset_path, index=False)
    write_jsonl(gold_path, [item.to_dict() for item in gold])

    metadata = {
        "name": "Argus-AuditBench-Synthetic",
        "config": asdict(cfg),
        "dataset_path": str(dataset_path),
        "gold_path": str(gold_path),
        "n_records": int(len(df)),
        "n_train": int((df["split"] == "train").sum()),
        "n_test": int((df["split"] == "test").sum()),
        "n_gold_pairs": len(gold),
        "gold_by_type": pd.Series([g.leakage_type for g in gold]).value_counts().to_dict(),
        "profile_counts": df["synthetic_profile"].value_counts().to_dict(),
    }
    write_json(metadata_path, metadata)

    return {
        "dataset": df,
        "gold": gold,
        "metadata": metadata,
        "dataset_path": dataset_path,
        "gold_path": gold_path,
        "metadata_path": metadata_path,
    }


def _build_families(cfg: SyntheticBenchmarkConfig, rng: np.random.Generator) -> list[dict[str, str]]:
    families = []
    for i in range(cfg.n_families):
        consensus = "".join(rng.choice(AMINO_ACIDS, size=120))
        families.append(
            {
                "enzyme_family": f"family_{i:02d}",
                "sequence_cluster": f"cluster_{i:02d}",
                "ec_number": f"{1 + i % 6}.{1 + (i // 3) % 8}.{1 + i % 9}.{i % 20}",
                "consensus_sequence": consensus,
            }
        )
    return families


def _build_substrates(cfg: SyntheticBenchmarkConfig) -> list[dict[str, str]]:
    names = [
        "glucose",
        "fructose",
        "lactate",
        "pyruvate",
        "ethanol",
        "glycerol",
        "ATP",
        "NADH",
        "succinate",
        "malate",
    ]
    smiles = [
        "C(C1C(C(C(C(O1)O)O)O)O)O",
        "C(C(C(C(C(=O)CO)O)O)O)O",
        "CC(C(=O)O)O",
        "CC(=O)C(=O)O",
        "CCO",
        "C(C(CO)O)O",
        "Nc1ncnc2n(cnc12)[C@@H]3O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]3O",
        "NC(=O)c1ccc[n+](c1)[C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O",
        "C(CC(=O)O)C(=O)O",
        "C(C(C(=O)O)O)C(=O)O",
    ]
    out = []
    for i in range(cfg.n_substrates):
        j = i % len(names)
        out.append(
            {
                "substrate_id": f"S{i:02d}",
                "substrate_name": names[j],
                "substrate_smiles": smiles[j],
            }
        )
    return out


def _build_assays(cfg: SyntheticBenchmarkConfig) -> list[dict[str, Any]]:
    ph_values = [6.0, 6.5, 7.0, 7.5]
    temps = [25, 30, 37, 42]
    buffers = ["PBS", "Tris-HCl", "HEPES", "MOPS"]
    methods = ["spectrophotometric", "fluorometric", "HPLC", "coupled_assay"]
    assays = []
    for i in range(cfg.n_assays):
        assays.append(
            {
                "assay_id": f"assay_{i:02d}",
                "ph": ph_values[i % len(ph_values)],
                "temperature_c": temps[(i // 2) % len(temps)],
                "buffer": buffers[i % len(buffers)],
                "assay_method": methods[(i // 3) % len(methods)],
            }
        )
    return assays


def _make_record(
    idx: int,
    split: str,
    rng: np.random.Generator,
    families: list[dict[str, str]],
    substrates: list[dict[str, str]],
    sources: list[str],
    assays: list[dict[str, Any]],
    label_pipelines: list[str],
    profile: str = "train_pool",
) -> dict[str, Any]:
    family = dict(rng.choice(families))
    substrate = dict(rng.choice(substrates))
    assay = dict(rng.choice(assays))
    source = str(rng.choice(sources))
    label_pipeline = str(rng.choice(label_pipelines))

    # Small per-family variant pool creates realistic near-duplicate entities:
    # the same canonical enzyme can appear under different measurements without
    # being an exact row duplicate.
    enzyme_variant = int(rng.integers(0, 12))
    enzyme_id = f"{family['enzyme_family']}_enzyme_{enzyme_variant:04d}"
    sequence = _mutate_sequence(family["consensus_sequence"], rng, mutation_rate=0.06)

    campaign_id = f"campaign::{source}::{family['enzyme_family']}::{assay['assay_id']}"
    reaction_id = f"rxn::{family['ec_number']}::{substrate['substrate_id']}"

    family_effect = int(family["enzyme_family"].split("_")[-1]) * 0.08
    substrate_effect = int(substrate["substrate_id"][1:]) * 0.03
    assay_effect = assay["ph"] * 0.04 + assay["temperature_c"] * 0.006
    noise = float(rng.normal(0, 0.18))
    log_kcat = 0.8 + family_effect + substrate_effect + assay_effect + noise
    log_km = -1.2 + substrate_effect - 0.03 * assay["ph"] + float(rng.normal(0, 0.12))

    return {
        "record_id": f"R{idx:05d}",
        "split": split,
        "synthetic_profile": profile,
        "seed_train_record_id": "",
        "enzyme_id": enzyme_id,
        "enzyme_family": family["enzyme_family"],
        "sequence": sequence,
        "sequence_cluster": family["sequence_cluster"],
        "ec_number": family["ec_number"],
        "organism": str(rng.choice(["E.coli", "S.cerevisiae", "B.subtilis", "A.niger"])),
        "substrate_id": substrate["substrate_id"],
        "substrate_name": substrate["substrate_name"],
        "substrate_smiles": substrate["substrate_smiles"],
        "reaction_id": reaction_id,
        "source_doi": source,
        "campaign_id": campaign_id,
        "assay_id": assay["assay_id"],
        "ph": assay["ph"],
        "temperature_c": assay["temperature_c"],
        "buffer": assay["buffer"],
        "assay_method": assay["assay_method"],
        "label_pipeline_id": label_pipeline,
        "kcat_value": round(float(np.exp(log_kcat)), 4),
        "km_value": round(float(np.exp(log_km)), 6),
        "log_kcat": round(float(log_kcat), 4),
        "log_km": round(float(log_km), 4),
    }


def _mutate_sequence(sequence: str, rng: np.random.Generator, mutation_rate: float) -> str:
    chars = np.array(list(sequence))
    mask = rng.random(len(chars)) < mutation_rate
    if mask.any():
        chars[mask] = rng.choice(AMINO_ACIDS, size=int(mask.sum()))
    return "".join(chars.tolist())
