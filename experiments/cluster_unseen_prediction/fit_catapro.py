#!/usr/bin/env python3
"""Fit the CataPro kcat head once on the locked CatPred trainval records."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from fit_unikp import (
    INPUT_HASHES, PROTEIN_HASHES, RECORD_ID, SHARD_SIZE, TARGET, THRESHOLDS,
    digest, protein_key, validate_inputs, verify_hash,
)

EPOCHS = 150
BATCH_SIZE = 64
SEED = 0
MOLT5_SHA256 = "111fc277b175d7b0586905424448e20f1dce1dc1b1e912c6e447921b7d8621b1"


def load_protein_features(directory, proteins):
    import numpy as np

    manifest = json.loads((directory / "training_manifest.json").read_text())
    design = json.loads((directory / "features" / "inputs.json").read_text())
    if (
        manifest["inputs"] != INPUT_HASHES or manifest["unique_protein_inputs"] != len(proteins)
        or manifest["runner_sha256"] != digest(Path(__file__).with_name("fit_unikp.py"))
        or any(manifest["protein_files"][key] != value for key, value in PROTEIN_HASHES.items())
        or any(manifest[key] != value for key, value in design.items())
    ):
        raise ValueError("Protein feature lineage does not match the locked UniKP run")
    blocks = []
    hashes = {}
    for start in range(0, len(proteins), SHARD_SIZE):
        path = directory / "features" / f"protein-{start:05d}.npy"
        block = np.load(path, allow_pickle=False)
        if block.shape != (min(SHARD_SIZE, len(proteins) - start), 1024) or block.dtype != np.float32:
            raise ValueError(f"Invalid ProtT5 feature block {path}")
        hashes[path.name] = digest(path)
        blocks.append(block)
    return np.concatenate(blocks), hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "catpred-predictions", "unikp-run", "author-assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    train, test, _ = validate_inputs(args)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import rdkit
    import torch
    import transformers
    from rdkit import RDLogger
    from transformers import T5Tokenizer

    sys.path.insert(0, str(args.author_assets.resolve()))
    from author_model import KcatModel
    from cache import encode, maccs

    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    RDLogger.DisableLog("rdApp.*")
    rows = train + test
    protein_keys = [protein_key(row["sequence"]) for row in rows]
    proteins = sorted(set(protein_keys), key=lambda key: (len(key), key))
    protein_index = {key: idx for idx, key in enumerate(proteins)}
    molecules = sorted({row["reactant_smiles"] for row in rows}, key=lambda value: (len(value), value))
    molecule_index = {key: idx for idx, key in enumerate(molecules)}

    protein, protein_shards = load_protein_features(args.unikp_run, proteins)
    prior = json.loads((args.author_assets / "full_cache" / "manifest.json").read_text())
    verify_hash(args.author_assets / "author_model.py", prior["author_head_sha256"])
    verify_hash(args.author_assets / "cache.py", prior["cache_script_sha256"])
    smoke = sorted({0, len(proteins) // 2, len(proteins) - 1})
    verified, protein_check = encode([" ".join(proteins[i]) for i in smoke],
                                     args.author_assets / "weights/prott5", 1024, device, 2, protein=True)
    for field, key in (("weights_sha256", "pytorch_model.bin"), ("config_sha256", "config.json"),
                       ("tokenizer_sha256", "spiece.model")):
        if protein_check[field] != PROTEIN_HASHES[key]:
            raise ValueError(f"Unexpected protein encoder provenance: {field}")
    np.testing.assert_allclose(verified, protein[smoke], atol=3e-5, rtol=1e-4)

    mol_weights = args.author_assets / "weights/molt5"
    verify_hash(mol_weights / "pytorch_model.bin", MOLT5_SHA256)
    fingerprints = np.array([maccs(value) for value in molecules], dtype=np.uint8)
    tokenizer = T5Tokenizer.from_pretrained(mol_weights, local_files_only=True)
    tokens = tokenizer(molecules, verbose=False).input_ids
    unknown = {value for value, ids in zip(molecules, tokens, strict=True) if tokenizer.unk_token_id in ids}
    if any(len(ids) < 2 for ids in tokens):
        raise ValueError("Empty MolT5 input")
    multi = {row[RECORD_ID] for row in rows if "." in row["reactant_smiles"]}
    print(f"Input preflight passed: {len(rows)} records, {len(multi)} multi-component, "
          f"{len(molecules)} unique SMILES, {len(unknown)} with unknown MolT5 tokens", flush=True)
    molecule, molecule_check = encode(molecules, mol_weights, 768, device, 32)
    p = [protein_index[key] for key in protein_keys]
    m = [molecule_index[row["reactant_smiles"]] for row in rows]
    features = np.column_stack((protein[p], molecule[m], fingerprints[m]))
    if features.shape != (len(rows), 1959) or not np.isfinite(features).all():
        raise ValueError("Incomplete CataPro feature matrix")
    feature_seconds = time.monotonic() - start
    x = torch.from_numpy(features).to(device)
    y = torch.tensor([float(row[TARGET]) for row in train], dtype=torch.float32, device=device)

    model = KcatModel(rate=0.0, device=str(device)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    generator = torch.Generator(device=device).manual_seed(SEED)
    start = time.monotonic()
    curve = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        batches = torch.randperm(len(train), generator=generator, device=device).split(BATCH_SIZE)
        epoch_losses = []
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            data = x[batch]
            prediction = model(data[:, :1024], data[:, 1024:]).flatten()
            loss = ((prediction - y[batch]).square().mean() + 1e-6).sqrt()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.detach())
        rmse = float(torch.stack(epoch_losses).mean())
        if not np.isfinite(rmse):
            raise ValueError(f"Non-finite training loss at epoch {epoch}")
        curve.append(rmse)
        if epoch == 1 or epoch % 10 == 0:
            print(f"CataPro epoch {epoch}/{EPOCHS}, mean batch RMSE {rmse:.6f}", flush=True)

    model.eval()
    with torch.inference_mode():
        predictions = torch.cat([model(batch[:, :1024], batch[:, 1024:]).flatten()
                                 for batch in x[len(train):].split(1024)]).cpu().numpy()
    if predictions.shape != (len(test),) or not np.isfinite(predictions).all():
        raise ValueError("Incomplete CataPro predictions")
    path = args.output / "catapro_predictions.csv"
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "predicted_log10_kcat"])
        writer.writerows((row[RECORD_ID], float(value)) for row, value in zip(test, predictions, strict=True))
    checkpoint = args.output / "catapro_head.pt"
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, checkpoint)
    counts = {}
    for name, members in (("trainval", train), ("test", test)):
        counts[name] = dict(Counter(
            "multicomponent" if row[RECORD_ID] in multi else "single_component" for row in members
        ))
        counts[name]["MolT5_unknown_token_records"] = sum(row["reactant_smiles"] in unknown for row in members)
    status = {
        "inputs": INPUT_HASHES, "runner_sha256": digest(Path(__file__)),
        "author_head_sha256": prior["author_head_sha256"], "feature_code_sha256": prior["cache_script_sha256"],
        "train_records": len(train), "test_records": len(test), "ood_memberships": THRESHOLDS,
        "input_representation": "raw complete CatPred reactant SMILES into both MolT5 and MACCS",
        "reactant_input_counts": counts, "unique_molecule_inputs": len(molecules),
        "unique_protein_inputs": len(proteins), "protein_shards_sha256": protein_shards,
        "protein_provenance": "exact CatPred-keyed UniKP cache, compared against fresh CataPro encoder on three lengths",
        "protein_check": protein_check, "molt5_check": molecule_check,
        "fits": 1, "initialization_seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "optimizer": "Adam, lr=0.001, weight_decay=0.01", "loss": "batch sqrt(MSE + 1e-6)",
        "selection": "fixed published default epoch budget, final epoch, no test or validation selection",
        "epoch_mean_batch_rmse": curve, "target": TARGET,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "rdkit": rdkit.__version__},
        "gpu": torch.cuda.get_device_name(device), "feature_seconds": feature_seconds,
        "fit_and_predict_seconds": time.monotonic() - start,
        "prediction_sha256": digest(path), "checkpoint_sha256": digest(checkpoint),
    }
    (args.output / "training_manifest.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    print(f"Completed one CataPro fit and {len(predictions)} held-out predictions.", flush=True)


if __name__ == "__main__":
    main()
