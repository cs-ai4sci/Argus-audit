#!/usr/bin/env python3
"""Prepare the official DLKcat benchmark as an Argus case-study CSV.

This script reconstructs the official train/dev/test split used by DLKcat from
the public GitHub repository. The split logic follows
``DeeplearningApproach/Code/model/run_model.py``:

1. Load ``Data/database/Kcat_combination_0918_wildtype_mutant.json``.
2. Keep records whose SMILES does not contain "." and whose kcat value is > 0.
3. Shuffle record order with NumPy seed 1234.
4. Split 80% train, then split the remaining 20% equally into dev and test.

The public model JSON does not retain DOI/PMID provenance. We therefore perform
a conservative enrichment from the SABIO-RK intermediate table when exact
metadata matches are available. Unmatched records keep source_pmid/source_doi
empty and are marked as BRENDA_or_unmatched_combined.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_RAW_ROOT = Path("data/raw/dlkcat/github/DLKcat")
DEFAULT_OUTPUT_DIR = Path("data/processed/dlkcat")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DLKcat Argus CSV.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT), help="DLKcat GitHub repository root.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument("--seed", type=int, default=1234, help="Official NumPy shuffle seed.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_official_records(raw_root)
    sabio_lookup = load_sabio_lookup(raw_root)
    prepared = build_argus_dataframe(records, sabio_lookup=sabio_lookup, seed=args.seed)

    output_csv = output_dir / "dlkcat_argus.csv"
    metadata_json = output_dir / "dlkcat_metadata.json"
    readme_md = output_dir / "README.md"

    prepared.to_csv(output_csv, index=False)
    metadata = build_metadata(prepared, raw_root=raw_root, seed=args.seed)
    metadata_json.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    readme_md.write_text(build_readme(metadata), encoding="utf-8")

    print(f"Wrote {output_csv}")
    print(f"Wrote {metadata_json}")
    print(f"Wrote {readme_md}")
    print(json.dumps(metadata["summary"], indent=2, ensure_ascii=False))


def load_official_records(raw_root: Path) -> list[dict[str, Any]]:
    json_path = raw_root / "DeeplearningApproach/Data/database/Kcat_combination_0918_wildtype_mutant.json"
    if not json_path.exists():
        raise FileNotFoundError(json_path)
    raw = json.loads(json_path.read_text(encoding="utf-8"))

    filtered = []
    for original_index, row in enumerate(raw):
        smiles = str(row.get("Smiles", ""))
        try:
            value = float(row.get("Value", 0))
        except (TypeError, ValueError):
            continue
        if "." in smiles or value <= 0:
            continue
        clean = dict(row)
        clean["original_index"] = original_index
        filtered.append(clean)
    return filtered


def load_sabio_lookup(raw_root: Path) -> dict[tuple[str, str, str, str, str], list[dict[str, str]]]:
    sabio_path = raw_root / "BayesianApproach/Data/database/analysis/sabiork/Kcat_sabio.txt"
    if not sabio_path.exists():
        return {}

    sabio = pd.read_csv(sabio_path, sep="\t", dtype=str).fillna("")
    lookup: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for _, row in sabio.iterrows():
        key = (
            norm(row.get("ECNumber", "")),
            norm(row.get("Substrate", "")),
            norm(row.get("Organism", "")),
            value_key(row.get("Value", "")),
            enzyme_type_family(row.get("EnzymeType", "")),
        )
        lookup[key].append(
            {
                "source_pmid": str(row.get("PubMedID", "")).strip(),
                "uniprot_id": str(row.get("UniprotID", "")).strip(),
                "sabio_entry_id": str(row.get("EntryID", "")).strip(),
                "sabio_enzyme_type": str(row.get("EnzymeType", "")).strip(),
            }
        )
    return lookup


def build_argus_dataframe(
    records: list[dict[str, Any]],
    sabio_lookup: dict[tuple[str, str, str, str, str], list[dict[str, str]]],
    seed: int,
) -> pd.DataFrame:
    # ``run_model.py`` uses the legacy global NumPy RNG:
    # ``np.random.seed(1234); np.random.shuffle(dataset)``.  ``default_rng``
    # produces a different permutation, so it cannot be used to reconstruct
    # the released record-level split.
    rng = np.random.RandomState(seed)
    order = np.arange(len(records))
    rng.shuffle(order)

    n_train = int(0.8 * len(records))
    remaining = len(records) - n_train
    n_dev = int(0.5 * remaining)
    train_indices = set(order[:n_train].tolist())
    dev_indices = set(order[n_train : n_train + n_dev].tolist())
    test_indices = set(order[n_train + n_dev :].tolist())

    rows = []
    for processed_index, row in enumerate(records):
        split = "train"
        if processed_index in dev_indices:
            split = "val"
        elif processed_index in test_indices:
            split = "test"

        ec_number = str(row.get("ECNumber", "")).strip()
        substrate = str(row.get("Substrate", "")).strip()
        smiles = str(row.get("Smiles", "")).strip()
        organism = str(row.get("Organism", "")).strip()
        sequence = str(row.get("Sequence", "")).strip()
        kcat = float(row.get("Value", 0))
        enzyme_type = str(row.get("Type", "")).strip() or "unknown"

        enrichment = enrich_from_sabio(row, sabio_lookup)
        sequence_hash = stable_hash(sequence)
        substrate_hash = stable_hash(smiles or substrate)
        enzyme_id = enrichment.get("uniprot_id") or f"seq_{sequence_hash[:12]}"
        source_pmid = enrichment.get("source_pmid", "")
        database_source = "SABIO-RK" if source_pmid else "BRENDA_or_unmatched_combined"

        rows.append(
            {
                "record_id": f"DLKCAT_{processed_index:05d}",
                "split": split,
                "official_split_note": "reconstructed_from_run_model_seed_1234",
                "original_index": int(row.get("original_index", processed_index)),
                "processed_index": processed_index,
                "enzyme_id": enzyme_id,
                "uniprot_id": enrichment.get("uniprot_id", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "sequence_cluster": f"exact_seq_{sequence_hash[:12]}",
                "enzyme_type": enzyme_type,
                "ec_number": ec_number,
                "ec_family": ec_family(ec_number),
                "organism": organism,
                "substrate_id": f"smiles_{substrate_hash[:12]}",
                "substrate_name": substrate,
                "substrate_smiles": smiles,
                "reaction_id": f"ec::{ec_number}::substrate::{substrate_hash[:12]}",
                "label_name": "kcat",
                "label_value": kcat,
                "label_unit": str(row.get("Unit", "")).strip(),
                "log10_label_value": round(math.log10(kcat), 8),
                "source_pmid": source_pmid,
                "source_doi": "",
                "database_source": database_source,
                "source_doi_or_pmid": source_pmid,
                "campaign_id": campaign_id(database_source, source_pmid, ec_number, organism),
                "assay_id": "assay_unknown",
                "ph": "",
                "temperature_c": "",
                "assay_method": "",
                "label_pipeline_id": "DLKcat_Kcat_combination_0918",
                "sabio_entry_id": enrichment.get("sabio_entry_id", ""),
                "sabio_enzyme_type": enrichment.get("sabio_enzyme_type", ""),
            }
        )

    return pd.DataFrame(rows)


def enrich_from_sabio(
    row: dict[str, Any],
    lookup: dict[tuple[str, str, str, str, str], list[dict[str, str]]],
) -> dict[str, str]:
    key = (
        norm(row.get("ECNumber", "")),
        norm(row.get("Substrate", "")),
        norm(row.get("Organism", "")),
        value_key(row.get("Value", "")),
        enzyme_type_family(row.get("Type", "")),
    )
    matches = lookup.get(key, [])
    if not matches:
        return {}

    pmids = sorted({m["source_pmid"] for m in matches if m.get("source_pmid")})
    uniprot_ids = sorted({m["uniprot_id"] for m in matches if m.get("uniprot_id")})
    entry_ids = sorted({m["sabio_entry_id"] for m in matches if m.get("sabio_entry_id")})
    enzyme_types = sorted({m["sabio_enzyme_type"] for m in matches if m.get("sabio_enzyme_type")})
    return {
        "source_pmid": ";".join(pmids),
        "uniprot_id": ";".join(uniprot_ids),
        "sabio_entry_id": ";".join(entry_ids),
        "sabio_enzyme_type": ";".join(enzyme_types),
    }


def build_metadata(df: pd.DataFrame, raw_root: Path, seed: int) -> dict[str, Any]:
    summary = {
        "n_records": int(len(df)),
        "split_counts": df["split"].value_counts().to_dict(),
        "unique_sequences": int(df["sequence"].nunique()),
        "unique_sequence_clusters": int(df["sequence_cluster"].nunique()),
        "unique_substrates": int(df["substrate_smiles"].nunique()),
        "unique_ec_numbers": int(df["ec_number"].nunique()),
        "unique_organisms": int(df["organism"].nunique()),
        "records_with_pmid": int((df["source_pmid"].astype(str) != "").sum()),
        "records_with_uniprot_id": int((df["uniprot_id"].astype(str) != "").sum()),
    }
    return {
        "dataset": "DLKcat",
        "summary": summary,
        "source_files": {
            "official_json": str(
                raw_root / "DeeplearningApproach/Data/database/Kcat_combination_0918_wildtype_mutant.json"
            ),
            "official_split_script": str(raw_root / "DeeplearningApproach/Code/model/run_model.py"),
            "sabio_intermediate": str(
                raw_root / "BayesianApproach/Data/database/analysis/sabiork/Kcat_sabio.txt"
            ),
            "paper_pdf": "data/raw/dlkcat/s41929-022-00798-z.pdf",
        },
        "split_reconstruction": {
            "seed": seed,
            "logic": "np.random.shuffle(indices) then 80% train, 10% val, 10% test as in run_model.py",
            "status": "reconstructed",
        },
        "provenance_limitations": [
            "The official model JSON does not retain DOI or PMID fields.",
            "PMID and UniProt enrichment is available only for exact matches to the SABIO-RK intermediate table.",
            "BRENDA-derived or unmatched combined records have blank source_pmid/source_doi.",
            "Assay pH, temperature, buffer, and method are not retained in the released DLKcat model input.",
        ],
    }


def build_readme(metadata: dict[str, Any]) -> str:
    summary = metadata["summary"]
    return f"""# DLKcat Argus Dataset

This directory contains a processed DLKcat case-study table for Argus.

## Files

- `dlkcat_argus.csv`: Argus-standard benchmark table.
- `dlkcat_metadata.json`: source files, split reconstruction notes, and limitations.

## Summary

- Records: {summary["n_records"]}
- Split counts: {summary["split_counts"]}
- Unique sequences: {summary["unique_sequences"]}
- Unique substrates: {summary["unique_substrates"]}
- Unique EC numbers: {summary["unique_ec_numbers"]}
- Unique organisms: {summary["unique_organisms"]}
- Records with recovered PMID: {summary["records_with_pmid"]}
- Records with recovered UniProt ID: {summary["records_with_uniprot_id"]}

## Split

The split is reconstructed from the official DLKcat training script:

```text
np.random.seed(1234)
np.random.shuffle(dataset)
train = first 80%
val = first half of remaining 20%
test = second half of remaining 20%
```

## Provenance Limitations

The official released model JSON contains EC number, organism, substrate,
SMILES, sequence, enzyme type, kcat value, and unit, but does not retain DOI or
PMID fields. This script enriches PMID and UniProt ID only when an exact match
to the available SABIO-RK intermediate table is found. Other records keep
`source_pmid` and `source_doi` blank.
"""


def stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def ec_family(ec_number: str) -> str:
    parts = ec_number.split(".")
    if len(parts) >= 3:
        return ".".join(parts[:3])
    return ec_number


def campaign_id(database_source: str, pmid: str, ec_number: str, organism: str) -> str:
    if pmid:
        return f"pmid::{pmid}::ec::{ec_number}"
    return f"{database_source}::ec::{ec_number}::organism::{norm(organism)}"


def norm(value: Any) -> str:
    return str(value).strip().lower()


def value_key(value: Any) -> str:
    try:
        return f"{float(value):.12g}"
    except (TypeError, ValueError):
        return norm(value)


def enzyme_type_family(value: Any) -> str:
    text = norm(value)
    if text.startswith("mutant"):
        return "mutant"
    if text.startswith("wildtype"):
        return "wildtype"
    return text


if __name__ == "__main__":
    main()
