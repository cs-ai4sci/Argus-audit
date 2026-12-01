#!/usr/bin/env python3
"""Fit the CatPred authors' adapted DLKcat model on the frozen kcat split."""

import argparse
import ast
import csv
import importlib.util
import json
import math
import time
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger, rdBase
from torch import nn

from fit_unikp import INPUT_HASHES, RECORD_ID, TARGET, THRESHOLDS, digest, validate_inputs, verify_hash

SOURCES = {
    "kcat-random_trainval_dlkcat.json": "0d1453d9ffdb0236b56a9ec63c4ecaf1ab2cfec3959cb3fcd9bce8b358920bdf",
    "kcat-random_test_dlkcat.json": "27715752b1063ae3d87789e0dd1c366b2d224d1739f8e8cf93e0193e6582a76d",
    "run_model_mpi.py": "5bfd06a3c4b382c709ddd2c5cc762ffd4f4057338d11d6fc6fd10de4a090628f",
    "preprocess_all.py": "b4b79aba666fc064da1ea849b273e074d40dd846fde38d5ec4663df1e09a95ec",
}
EPOCHS = 20
BATCH = 32
SEED = 0
LOG2_PER_LOG10 = math.log2(10.0)


def load_author_model(path):
    # Run only the released architecture, excluding its top-level OOD/test evaluation.
    module = ast.parse(path.read_text(), filename=str(path))
    node, = (node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "KcatPrediction")
    namespace = {"__name__": "dlkcat", "nn": nn, "torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["KcatPrediction"]


def load_preprocessor(path):
    spec = importlib.util.spec_from_file_location("dlkcat_preprocess", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def join_published(rows, path):
    author = json.loads(path.read_text())
    result = []
    for row, adapted in zip(rows, author, strict=True):
        value = float(adapted["Value"])
        if (adapted["Sequence"] != row["sequence"] or adapted["ECNumber"] != row["ec"]
                or adapted["Organism"] != str(int(float(row["taxonomy_id"])))
                or adapted["Unit"] != "s^(-1)"
                or not math.isclose(math.log10(value), float(row[TARGET]), rel_tol=0, abs_tol=1e-10)
                or adapted["Smiles"] not in row["reactant_smiles"].split(".")):
            raise ValueError(f"Author DLKcat input mismatch for {row[RECORD_ID]}")
        result.append(adapted["Smiles"])
    return result


def featurize(train, test, raw_test, directory):
    train_smiles = join_published(train, directory / "kcat-random_trainval_dlkcat.json")
    raw_smiles = join_published(raw_test, directory / "kcat-random_test_dlkcat.json")
    # Keep the raw author test order through batch construction because author
    # unmasked padding makes a row's prediction depend on its batch shape.
    # The fixed invalid-hydrogen exclusion is removed from output.
    pre = load_preprocessor(directory / "preprocess_all.py")

    @cache
    def compound(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms() or "." in smiles:
            raise ValueError(f"Invalid released single-substrate SMILES: {smiles}")
        mol = Chem.AddHs(mol)
        atoms = pre.create_atoms(mol)
        neighbors = pre.create_ijbonddict(mol)
        tokens = pre.extract_fingerprints(atoms, neighbors, radius=2)
        if len(tokens) != mol.GetNumAtoms():
            raise ValueError(f"DLKcat fingerprint count differs from its graph: {smiles}")
        edges = np.asarray([(a, b) for bnd in mol.GetBonds() for a, b in (
            (bnd.GetBeginAtomIdx(), bnd.GetEndAtomIdx()),
            (bnd.GetEndAtomIdx(), bnd.GetBeginAtomIdx()),
        )], dtype=np.int64).reshape(-1, 2)
        return tokens, edges

    @cache
    def sequence(text):
        return pre.split_sequence(text, 3)

    training = [(compound(smiles), sequence(row["sequence"])) for row, smiles in zip(train, train_smiles, strict=True)]
    fp_unk, word_unk = len(pre.fingerprint_dict), len(pre.word_dict)
    evaluation = [(compound(smiles), sequence(row["sequence"])) for row, smiles in zip(raw_test, raw_smiles, strict=True)]
    # Temporary IDs may be allocated by the original WL extractor for unseen
    # graphs, but only fitted IDs and the reserved neutral OOV embeddings
    # are passed to the model.
    fp_oov = [int(np.count_nonzero(tokens >= fp_unk)) for (tokens, _), _ in evaluation]
    word_oov = [int(np.count_nonzero(tokens >= word_unk)) for _, tokens in evaluation]
    evaluation = [((np.minimum(fp, fp_unk), edges), np.minimum(words, word_unk))
                  for (fp, edges), words in evaluation]
    if [row[RECORD_ID] for row in raw_test if row[RECORD_ID] != "23536"] != [row[RECORD_ID] for row in test]:
        raise ValueError("Test order differs after the fixed exclusion")
    info = {
        "training_vocabulary_sizes": {"fingerprint": fp_unk, "protein_trigram": word_unk},
        "test_oov_records": {
            "fingerprint": sum(n > 0 for row, n in zip(raw_test, fp_oov) if row[RECORD_ID] != "23536"),
            "protein_trigram": sum(n > 0 for row, n in zip(raw_test, word_oov) if row[RECORD_ID] != "23536"),
        },
        "multi_component_reactant_records_reduced_to_one": {
            "trainval": sum("." in row["reactant_smiles"] for row in train),
            "test": sum("." in row["reactant_smiles"] for row in test),
        },
        "selected_substrate_coverage": {"trainval": len(train), "test": len(test)},
    }
    return training, evaluation, fp_unk, word_unk, info


def batch_inputs(records, device):
    n = len(records)
    max_atoms = max(len(fp) for (fp, _), _ in records)
    max_words = max(len(words) for _, words in records)
    compounds = np.zeros((n, max_atoms), dtype=np.int64)
    proteins = np.zeros((n, max_words), dtype=np.int64)
    edge_indices = []
    for i, ((fp, edges), words) in enumerate(records):
        compounds[i, :len(fp)] = fp
        proteins[i, :len(words)] = words
        edge_indices.append(i * max_atoms * max_atoms + edges[:, 0] * max_atoms + edges[:, 1])
    indices = torch.from_numpy(np.concatenate(edge_indices)).to(device)
    adjacency = torch.zeros((n, max_atoms, max_atoms), dtype=torch.float32, device=device)
    adjacency.view(-1).index_fill_(0, indices, 1)
    return torch.from_numpy(compounds).to(device), adjacency, torch.from_numpy(proteins).to(device)


def fit_and_predict(model, training, evaluation, labels, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-6,
                                 fused=device.type == "cuda")
    generator = torch.Generator().manual_seed(SEED)
    curve = []
    for epoch in range(1, EPOCHS + 1):
        if epoch % 10 == 0:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
        model.train()
        perm = torch.randperm(len(training), generator=generator)
        losses = []
        for batch in perm.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            out = model(*batch_inputs([training[i] for i in batch.tolist()], device)).flatten()
            loss = nn.functional.mse_loss(out, labels[batch.to(device)])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        avg = torch.stack(losses).mean().item()
        if not math.isfinite(avg):
            raise ValueError(f"Nonfinite training loss at epoch {epoch}")
        curve.append(avg)
        print(f"DLKcat epoch {epoch}/{EPOCHS}, mean batch MSE (log2 kcat): {avg:.5f}", flush=True)
    model.eval()
    with torch.inference_mode():
        values = torch.cat([
            model(*batch_inputs(evaluation[start:start + BATCH], device)).flatten()
            for start in range(0, len(evaluation), BATCH)
        ]).cpu().numpy() / LOG2_PER_LOG10
    return values, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "catpred-predictions", "author-assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    train, test, raw_test = validate_inputs(args)
    for name, expected in SOURCES.items():
        verify_hash(args.author_assets / name, expected)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    RDLogger.DisableLog("rdApp.warning")
    start = time.monotonic()
    training, evaluation, fp_unk, word_unk, counts = featurize(train, test, raw_test, args.author_assets)
    feature_seconds = time.monotonic() - start
    print(f"Validated released single-substrate inputs. {json.dumps(counts, sort_keys=True)}", flush=True)
    if args.verify_only:
        model = load_author_model(args.author_assets / "run_model_mpi.py")(fp_unk + 1, word_unk + 1, 20, 3, 3, 11, 3)
        with torch.inference_mode():
            if not torch.isfinite(model(*batch_inputs(training[:4], torch.device("cpu")))).all():
                raise ValueError("Local author-architecture smoke failed")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    model = load_author_model(args.author_assets / "run_model_mpi.py")(fp_unk + 1, word_unk + 1, 20, 3, 3, 11, 3).to(device)
    with torch.no_grad():
        model.embed_fingerprint.weight[fp_unk].zero_()
        model.embed_word.weight[word_unk].zero_()
    labels = torch.tensor([float(row[TARGET]) * LOG2_PER_LOG10 for row in train], dtype=torch.float32, device=device)
    start = time.monotonic()
    values, curve = fit_and_predict(model, training, evaluation, labels, device)
    prediction_rows = [(row[RECORD_ID], float(value)) for row, value in zip(raw_test, values, strict=True)
                       if row[RECORD_ID] != "23536"]
    if len(prediction_rows) != len(test) or not all(math.isfinite(value) for _, value in prediction_rows):
        raise ValueError("Incomplete or nonfinite held-out predictions")
    path = args.output / "dlkcat_predictions.csv"
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "predicted_log10_kcat"])
        writer.writerows(prediction_rows)
    checkpoint = args.output / "dlkcat.pt"
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, checkpoint)
    manifest = {
        "inputs": INPUT_HASHES, "runner_sha256": digest(Path(__file__)), "author_inputs_sha256": SOURCES,
        "author_implementation": "CatPred external/DLKcat run_model_mpi.py class and preprocess_all.py",
        "train_records": len(train), "test_records": len(test), "ood_memberships": THRESHOLDS, **counts,
        "architecture": {"embedding_dim": 20, "layer_gnn": 3, "layer_cnn": 3, "window": 11, "layer_output": 3},
        "vocabulary_policy": "training-only embedding vocabularies, neutral OOV vectors",
        "padding_policy": "original unmasked zero-token padding, 32 rows in raw published test order",
        "input_representation": "cofactor-filtered single-substrate SMILES from released CatPred DLKcat JSON, verified by sequence, EC, organism, label and original reactant components",
        "training_target": "log2 kcat, as in author preprocessing", "target": TARGET,
        "optimizer": "Adam, lr=0.001, weight_decay=1e-6, lr multiplied by 0.5 before epochs 10 and 20",
        "loss": "MSE", "fits": 1, "epochs": EPOCHS, "batch_size": BATCH, "initialization_seed": SEED,
        "selection": "fixed final epoch, no held-out or validation selection", "epoch_mean_batch_mse": curve,
        "versions": {"torch": torch.__version__, "rdkit": rdBase.rdkitVersion, "numpy": np.__version__},
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "feature_seconds": feature_seconds, "fit_and_predict_seconds": time.monotonic() - start,
        "prediction_sha256": digest(path), "checkpoint_sha256": digest(checkpoint),
    }
    (args.output / "training_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Completed one DLKcat fit and {len(prediction_rows)} held-out predictions.", flush=True)


if __name__ == "__main__":
    main()
