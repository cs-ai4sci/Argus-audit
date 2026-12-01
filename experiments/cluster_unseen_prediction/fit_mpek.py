#!/usr/bin/env python3
"""Fit the released MPEK CGC architecture on CatPred with sparse matched Km labels."""

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from functools import cache
from pathlib import Path

from fit_catapro import load_protein_features
from fit_unikp import INPUT_HASHES, PROTEIN_HASHES, RECORD_ID, TARGET, THRESHOLDS, digest, protein_key, read_csv, validate_inputs, verify_hash

MPEK_COMMIT = "79da9945a6583f704d21368e3ea64c2605f573e9"
MOLEBERT_COMMIT = "2feff8a33e3634b66b7408e2e2780fc9d960909f"
MOLEBERT_SHA256 = "375cd40af9f21d2a92ed1acbdea9efad14254c36703bb0e3a7e433e09e624ce1"
KM_TRAINVAL_SHA256 = "d94608500a0fa049e0082f1eeb4b12603f56ee5b4a540f1772666557d8a524ec"
KM_TARGET = "log10km_mean"
SEED = 0
EPOCHS = 50
BATCH_SIZE = 64


def finite_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@cache
def canonical(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol and mol.GetNumAtoms() else None


def assay_key(row, smiles_column):
    molecule = canonical(row[smiles_column])
    ph = finite_float(row["ph"])
    temperature = finite_float(row["temperature"])
    if not molecule or ph is None or temperature is None:
        return None
    return row["sequence"], molecule, ph, temperature, row["ec"], row["taxonomy_id"]


def auxiliary_labels(train, test, km_train):
    forbidden = {(row["sequence"], canonical(row["reactant_smiles"])) for row in test}
    candidates = defaultdict(list)
    for row in km_train:
        key = assay_key(row, "substrate_smiles")
        value = finite_float(row[KM_TARGET])
        if key and key[:2] not in forbidden and value is not None:
            candidates[key].append((row[RECORD_ID], value))
    matches = {}
    for row in train:
        key = assay_key(row, "reactant_smiles")
        hits = candidates.get(key, [])
        if len(hits) == 1:
            matches[row[RECORD_ID]] = hits[0]
    return matches


def protein_embeddings(sequences, args, device):
    import numpy as np
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    for name, sha in PROTEIN_HASHES.items():
        verify_hash(args.prott5 / name, sha)
    old_keys = sorted(set(map(protein_key, sequences)), key=lambda key: (len(key), key))
    old_features, hashes = load_protein_features(args.unikp_run, old_keys)
    old_position = {key: idx for idx, key in enumerate(old_keys)}
    new_keys = sorted({re.sub(r"[UZOB]", "X", seq[:1023]) for seq in sequences}, key=lambda key: (len(key), key))
    position = {key: idx for idx, key in enumerate(new_keys)}
    tok = T5Tokenizer.from_pretrained(args.prott5, do_lower_case=False, legacy=False, local_files_only=True)
    old_tok = T5Tokenizer.from_pretrained(args.prott5, do_lower_case=False, legacy=True, local_files_only=True)

    features = np.empty((len(new_keys), 1024), dtype=np.float32)
    fresh = []
    reused = []
    for index in range(0, len(new_keys), 128):
        keys = new_keys[index:index + 128]
        text = [" ".join(key) for key in keys]
        now = tok(text, truncation=True, max_length=1024)["input_ids"]
        before = old_tok(text, truncation=True, max_length=1024)["input_ids"]
        for offset, key in enumerate(keys):
            i = index + offset
            if key in old_position and now[offset] == before[offset]:
                features[i] = old_features[old_position[key]]
                reused.append(i)
            else:
                fresh.append(i)
    print(f"ProtT5: {len(reused)} token-identical cached sequences, {len(fresh)} fresh sequences", flush=True)
    smoke = [reused[0], reused[len(reused) // 2], reused[-1]] if reused else []
    to_encode = smoke + fresh
    model = T5EncoderModel.from_pretrained(args.prott5, local_files_only=True).to(device).eval()
    for start in range(0, len(to_encode), 8):
        indices = to_encode[start:start + 8]
        encoded = tok([" ".join(new_keys[i]) for i in indices], truncation=True, max_length=1024,
                      padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            for batch_position, i in enumerate(indices):
                length = int(encoded.attention_mask[batch_position].sum())
                pooled = hidden[batch_position, :length - 1].mean(dim=0).cpu().numpy()
                if i in smoke:
                    np.testing.assert_allclose(pooled, features[i], atol=3e-5, rtol=1e-4)
                else:
                    features[i] = pooled
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    indices = [position[re.sub(r"[UZOB]", "X", seq[:1023])] for seq in sequences]
    return features[indices], {
        "prott5_weight_sha256": PROTEIN_HASHES,
        "same_input_token_cached_proteins": len(reused),
        "fresh_proteins": len(fresh),
        "protein_cache_validation_reencoded": len(smoke),
        "protein_cache_shards": hashes,
    }


def ligand_embeddings(smiles, args, device):
    import numpy as np
    import torch
    from Mole_BERT.loader import allowable_features, mol_to_graph_data_obj_simple
    from Mole_BERT.model import GNN
    from rdkit import Chem
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_mean_pool

    verify_hash(args.molebert_weights, MOLEBERT_SHA256)
    gnn = GNN(num_layer=5, emb_dim=300).to(device).eval()
    gnn.load_state_dict(torch.load(args.molebert_weights, map_location="cpu", weights_only=True))
    # Upstream pretrain.py uses DataLoaderMaskingPred, which emits [119, 0].
    atom_types = allowable_features["possible_atomic_num_list"]
    if atom_types != list(range(1, 119)):
        raise ValueError("The released Mole-BERT atom mapping has changed")
    atom_types.extend([None, 0])
    keys = sorted(set(smiles))
    position = {key: idx for idx, key in enumerate(keys)}
    features = []
    wildcard_smiles = set()
    with torch.inference_mode():
        for start in range(0, len(keys), 64):
            graphs = []
            for value in keys[start:start + 64]:
                molecule = Chem.MolFromSmiles(value)
                if molecule is None or molecule.GetNumAtoms() == 0:
                    raise ValueError(f"Unencodable CatPred SMILES {value!r}")
                graph = mol_to_graph_data_obj_simple(molecule)
                wildcard = graph.x[:, 0] == 119
                if bool(wildcard.any()):
                    wildcard_smiles.add(value)
                    graph.x[wildcard, 1] = 0
                graphs.append(graph)
            batch = Batch.from_data_list(graphs).to(device)
            features.append(global_mean_pool(gnn(batch), batch.batch).cpu().numpy())
    return np.concatenate(features)[[position[value] for value in smiles]], len(keys), wildcard_smiles


def mpek_head(device):
    import torch
    from MTLKcatKM.layers.mlp import MLP
    from MTLKcatKM.layers.ple import ExpertModule, PLE

    original = ExpertModule.forward

    def batch_safe_experts(self, share_x, task_x):
        shared = torch.stack([expert(share_x) for expert in self.share_expert], dim=1)
        tasks = [torch.stack([expert(x) for expert in experts], dim=1)
                 for experts, x in zip(self.task_experts, task_x, strict=True)]
        return shared, tasks

    ExpertModule.forward = batch_safe_experts

    class MpekHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pro2lig = torch.nn.Linear(1024, 300)
            self.multi_block = PLE(experts_in=600, experts_out=768, experts_hidden=768,
                                   expert_hid_layer=1, dropout_rate=0.2, num_experts=4,
                                   num_tasks=2, num_ple_layers=1)
            self.towers = torch.nn.ModuleList(
                [MLP(layer_num=3, in_size=768, hidden_size=128, out_size=1, dropout_rate=0)
                 for _ in range(2)]
            )

        def forward(self, protein, ligand):
            encoded = torch.cat([ligand, self.pro2lig(protein)], dim=1)
            task_features = self.multi_block(encoded)
            return torch.cat([tower(feats) for tower, feats in zip(self.towers, task_features, strict=True)], dim=1)

    head = MpekHead().to(device).eval()
    with torch.inference_mode():
        protein = torch.linspace(-0.2, 0.2, 4 * 1024, device=device).reshape(4, 1024)
        ligand = torch.linspace(0.2, -0.2, 4 * 300, device=device).reshape(4, 300)
        actual = head(protein, ligand)
        try:
            ExpertModule.forward = original
            expected = torch.cat([head(p[None, :], l[None, :]) for p, l in zip(protein, ligand, strict=True)])
        finally:
            ExpertModule.forward = batch_safe_experts
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
    return head


def train_head(protein, ligand, labels, train_count, device):
    import numpy as np
    import torch

    mean = np.nanmean(labels, axis=0)
    scale = np.nanstd(labels, axis=0) + 1e-5
    target = (labels - mean) / scale
    valid = torch.as_tensor(np.isfinite(target), device=device)
    y = torch.as_tensor(np.nan_to_num(target), dtype=torch.float32, device=device)
    p = torch.as_tensor(protein, device=device)
    m = torch.as_tensor(ligand, device=device)
    torch.manual_seed(SEED)
    model = mpek_head(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6, fused=device.type == "cuda")
    rng = torch.Generator(device=device).manual_seed(SEED)
    curve = []
    for epoch in range(EPOCHS):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for indices in torch.randperm(train_count, generator=rng, device=device).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            predictions = model(p[indices], m[indices])
            target_mask = valid[indices]
            error = (predictions - y[indices]).square() * target_mask
            loss = (error.sum(dim=0) / (target_mask.sum(dim=0) + 1e-5)).sum()
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
        value = float(loss_sum) / math.ceil(train_count / BATCH_SIZE)
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite training loss at epoch {epoch + 1}")
        curve.append(value)
        print(f"MPEK adapted epoch {epoch + 1}/{EPOCHS}, normalized loss {value:.5f}", flush=True)
    model.eval()
    with torch.inference_mode():
        prediction = torch.cat([model(x, z) for x, z in
                                zip(p[train_count:].split(256), m[train_count:].split(256), strict=True)])
    return (prediction[:, 0].cpu().numpy() * scale[0] + mean[0]), model, curve, mean, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "catpred-predictions", "km-train", "unikp-run", "prott5",
                 "author-source", "molebert-weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-matches", action="store_true")
    args = parser.parse_args()
    train, test, _ = validate_inputs(args)
    verify_hash(args.km_train, KM_TRAINVAL_SHA256)

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    km_matches = auxiliary_labels(train, test, read_csv(args.km_train))
    print(f"Verified {len(km_matches)} auxiliary Km labels in CatPred kcat trainval, none on test keys", flush=True)
    if not km_matches:
        raise ValueError("No verified paired Km labels for MPEK multitask training")
    if args.check_matches:
        return

    start = time.monotonic()
    args.output.mkdir(exist_ok=False, parents=True)
    sys.path.insert(0, str(args.author_source.resolve()))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import rdkit
    import torch
    import torch_geometric
    import transformers

    device = torch.device(args.device)
    rows = train + test
    protein, protein_metadata = protein_embeddings([row["sequence"] for row in rows], args, device)
    ligand, unique_graphs, wildcard_smiles = ligand_embeddings([row["reactant_smiles"] for row in rows], args, device)
    if not np.isfinite(protein).all() or not np.isfinite(ligand).all():
        raise ValueError("Nonfinite frozen MPEK features")
    feature_seconds = time.monotonic() - start
    labels = np.asarray([(float(row[TARGET]), km_matches.get(row[RECORD_ID], (None, np.nan))[1])
                         for row in train], dtype=np.float32)
    prediction, model, curve, mean, scale = train_head(protein, ligand, labels, len(train), device)
    if len(prediction) != len(test) or not np.isfinite(prediction).all():
        raise ValueError("Incomplete MPEK kcat predictions")
    predictions = args.output / "mpek_predictions.csv"
    with predictions.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "predicted_log10_kcat"])
        writer.writerows((row[RECORD_ID], float(value)) for row, value in zip(test, prediction, strict=True))
    matching = args.output / "km_train_matches.csv"
    with matching.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["kcat_train_record_id", "km_train_record_id", "log10km_mean"])
        writer.writerows((record_id, *value) for record_id, value in km_matches.items())
    weights = args.output / "mpek_head.pt"
    torch.save(model.state_dict(), weights)
    report = {
        "model": "MPEK (adapted)",
        "upstream": {"mpek_commit": MPEK_COMMIT, "molebert_commit": MOLEBERT_COMMIT,
                     "molebert_weights_sha256": MOLEBERT_SHA256},
        "inputs": {**INPUT_HASHES, "km_trainval": digest(args.km_train)},
        "train_records": len(train), "test_records": len(test), "ood_memberships": THRESHOLDS,
        "target": TARGET, "auxiliary_target": KM_TARGET, "auxiliary_matched_train_records": len(km_matches),
        "target_units": "log10(s^-1)", "auxiliary_target_units": "log10(mM)",
        "auxiliary_matching": "exact sequence, canonical complete reactant versus substrate, finite exact pH and temperature, EC and taxonomy; unique matches from CatPred Km trainval; reject every kcat test sequence+canonical-reactant key",
        "auxiliary_caveat": "CatPred kcat and Km are separately aggregated; metadata matching does not prove one shared assay",
        "condition_inputs": "disabled pH, temperature and organism so all models use enzyme and reactants only",
        "ligand_inputs": "Mole-BERT mean pool of whole reactant graphs, including disconnected graph components; the published MPEK cohort excluded dot-separated substrates",
        "disconnected_train_records": sum("." in row["reactant_smiles"] for row in train),
        "disconnected_test_records": sum("." in row["reactant_smiles"] for row in test),
        "wildcard_atom_encoding": "RDKit atomic number 0 encoded as pretrained [119, 0] node mask used by Mole-BERT pretrain.py/DataLoaderMaskingPred; neighboring bonds retained",
        "wildcard_unique_reactants": len(wildcard_smiles),
        "wildcard_train_records": sum(row["reactant_smiles"] in wildcard_smiles for row in train),
        "wildcard_test_records": sum(row["reactant_smiles"] in wildcard_smiles for row in test),
        "unique_graphs": unique_graphs, "protein": protein_metadata,
        "model_details": "released PLE/CGC and MLP layers; source task gate retained; expert stacking corrected to preserve author single-example behavior in batches",
        "fits": 1, "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "optimizer": "AdamW, lr=0.0001, weight_decay=0.000001",
        "loss": "sum of per-task masked MSE, targets standardized using train labels only",
        "normalizer": {"mean": mean.tolist(), "std": scale.tolist()},
        "epoch_selection": "fixed final epoch; no validation or test-based selection",
        "training_loss_curve": curve, "seconds_features": feature_seconds, "seconds_total": time.monotonic() - start,
        "predictions_sha256": digest(predictions), "km_matches_sha256": digest(matching),
        "head_weights_sha256": digest(weights), "fit_script_sha256": digest(Path(__file__)),
        "upstream_source_sha256": {
            str(path): digest(args.author_source / path) for path in map(Path, [
                "MTLKcatKM/layers/ple.py", "MTLKcatKM/layers/mlp.py", "Mole_BERT/model.py", "Mole_BERT/loader.py",
                "Mole_BERT/pretrain.py", "Mole_BERT/dataloader.py", "Mole_BERT/util.py"])
        },
        "versions": {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
                     "transformers": transformers.__version__, "rdkit": rdkit.__version__},
    }
    (args.output / "training_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"MPEK fit complete: {len(prediction)} aligned predictions", flush=True)


if __name__ == "__main__":
    main()
