#!/usr/bin/env python3
"""Fit one UniKP regressor on the locked CatPred kcat split."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import pickle
import platform
import re
import sys
import time
from collections import Counter
from functools import cache
from pathlib import Path

INPUT_HASHES = {
    "train": "99d6a214242dc709a5ab50475116386e1a204215565acf35888dce3621d8f44b",
    "test": "c531ef2d38b1eb7c02f956d7f9ce5e47c58123eca0bb36d965cecd13dcc6cae2",
    "catpred_predictions": "27e566974b7f7e6fc73573ab035225e3a832a05d3a7673ceca6d0b2826b042c3",
}
ADAPTER_HASHES = {
    "UniKP_Kcat_v2.py": "3d48d3628655f85524b633bdb199b0996feb471a90a3b8c31387efdc67dddd8b",
    "build_vocab.py": "6ad71f61ae95c5c61edcfcd540bd263ae6d9c0d1374ac98685c28142af91bba6",
    "pretrain_trfm.py": "953c4ed4143637df22a8a9f7201853c3fff75660ddab3f0c7b8c53efe66c31a4",
    "dataset.py": "944cf0e14302105de1ff22350eb65c83797fb5a252a57b0de5841750b82b0470",
    "utils.py": "7e2ec3e2ed9af6a7c3c7cfb4025bfcd8f4fc34e6783203d36ad58f2e241a2feb",
    "enumerator.py": "e08af55c68d946819a5254e730ae6e7f24a6e3083267423ca7d274a19c51b459",
    "vocab.pkl": "21a66c850a3222547ec0fbd30c05fe587d66d22d3de2ee2195c58250fe486fb7",
    "trfm_12_23000.pkl": "6b56c8c05d048e7c7d143c4e3ba2bc6f76e5eda2358798cf636210406a700eb2",
}
PROTEIN_HASHES = {
    "pytorch_model.bin": "c06141d42e93c12b5f6d95c701952156bd4079661f5f2d981d0d2036ba96dae9",
    "config.json": "899fe63bf0178fd23583eca238ade81d56a1779c344741f391c3902855c64b77",
    "spiece.model": "74da7b4afcde53faa570114b530c726135bdfcdb813dec3abfb27f9d44db7324",
}
THRESHOLDS = {99: 343, 80: 286, 60: 213, 40: 133}
RECORD_ID = "Unnamed: 0"
TARGET = "log10kcat_max"
SHARD_SIZE = 128
SMILES_BATCH_SIZE = 100


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 does not match the locked input: {path}")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def by_id(rows, column):
    index = {row[column]: row for row in rows}
    if "" in index or len(index) != len(rows):
        raise ValueError(f"Missing or duplicate ID in {column}")
    return index


def validate_inputs(args):
    for name, expected in INPUT_HASHES.items():
        verify_hash(getattr(args, name), expected)
    train = read_csv(args.train)
    raw_test = read_csv(args.test)
    train_index, test_index = by_id(train, RECORD_ID), by_id(raw_test, RECORD_ID)
    if len(train) != 20835 or len(raw_test) != 2316 or train_index.keys() & test_index.keys():
        raise ValueError("Unexpected membership in the CatPred trainval/test split")
    excluded = test_index.pop("23536")
    if excluded["reactant_smiles"] != "[H]":
        raise ValueError("The existing CatPred [H] exclusion could not be verified")
    test = list(test_index.values())
    existing = by_id(read_csv(args.catpred_predictions), "record_id")
    if test_index.keys() != existing.keys():
        raise ValueError("CatPred prediction IDs do not match the locked test IDs")

    clusters = {
        threshold: {row[f"sequence_{threshold}cluster"] for row in train}
        for threshold in THRESHOLDS
    }
    counts = dict.fromkeys(THRESHOLDS, 0)
    for row in train + test:
        if not row["sequence"] or not row["reactant_smiles"] or not math.isfinite(float(row[TARGET])):
            raise ValueError(f"Invalid supervised record {row[RECORD_ID]}")
    for record_id, row in test_index.items():
        reference = existing[record_id]
        if (
            row["sequence"] != reference["sequence"]
            or row["reactant_smiles"] != reference["reactant_smiles"]
            or float(row[TARGET]) != float(reference["actual_log10_kcat"])
            or not math.isfinite(float(reference["predicted_log10_kcat"]))
        ):
            raise ValueError(f"CatPred input/label mismatch for {record_id}")
        for threshold, known in clusters.items():
            is_ood = row[f"sequence_{threshold}cluster"] not in known
            if str(is_ood) != reference[f"ood_{threshold}"]:
                raise ValueError(f"OOD{threshold} membership mismatch for {record_id}")
            counts[threshold] += is_ood
    if counts != THRESHOLDS:
        raise ValueError(f"Unexpected OOD counts: {counts}")
    return train, test, raw_test


def protein_key(sequence):
    if len(sequence) > 1000:
        sequence = sequence[:500] + sequence[-500:]
    return re.sub(r"[UZOB]", "X", sequence)


def smiles_encoder(adapter):
    import torch

    sys.path.insert(0, str(adapter.resolve()))
    from build_vocab import WordVocab
    from pretrain_trfm import TrfmSeq2seq
    from utils import split

    class AuthorVocabulary(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("__main__", "WordVocab"):
                return WordVocab
            if (module, name) == ("collections", "Counter"):
                return Counter
            raise pickle.UnpicklingError(f"Unexpected vocabulary class {module}.{name}")

    with (adapter / "vocab.pkl").open("rb") as stream:
        vocab = AuthorVocabulary(stream).load()
    model = TrfmSeq2seq(len(vocab), 256, len(vocab), 4)
    state = torch.load(adapter / "trfm_12_23000.pkl", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    def encode(values):
        encoded = []
        for value in values:
            tokens = split(value).split()
            if len(tokens) > 218:
                tokens = tokens[:109] + tokens[-109:]
            ids = [3] + [vocab.stoi.get(token, 1) for token in tokens] + [2]
            encoded.append(ids + [0] * (220 - len(ids)))
        with torch.inference_mode():
            return model.encode(torch.tensor(encoded).t())

    return encode


def protein_encoder(directory, device):
    import numpy as np
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(str(directory), do_lower_case=False, local_files_only=True)
    load_options = {}
    if device.type == "mps":
        load_options = {"low_cpu_mem_usage": True, "device_map": {"": str(device)}}
    model = T5EncoderModel.from_pretrained(
        str(directory), local_files_only=True, torch_dtype=torch.float32, **load_options
    ).to(device).eval()
    if model.config.d_model != 1024:
        raise ValueError("Unexpected ProtT5 hidden dimension")

    def encode(values):
        tokens = tokenizer([" ".join(value) for value in values], add_special_tokens=True,
                           padding=True, return_tensors="pt")
        lengths = tokens.attention_mask.sum(dim=1).tolist()
        with torch.inference_mode():
            hidden = model(input_ids=tokens.input_ids.to(device),
                           attention_mask=tokens.attention_mask.to(device)).last_hidden_state.cpu()
        pooled = []
        for index, length in enumerate(lengths):
            if length != len(values[index]) + 1 or tokens.input_ids[index, length - 1] != tokenizer.eos_token_id:
                raise ValueError("ProtT5 tokenization did not produce one token per residue plus EOS")
            content = hidden[index, :length - 1]
            pooled.append(content.to(torch.float64).mean(dim=0).to(torch.float32).numpy())
        return np.asarray(pooled)

    return encode


def validate_features(features, count, name):
    import numpy as np

    if features.shape != (count, 1024) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError(f"Invalid {name} feature block")


def assert_batch_matches_single(encode, values):
    import numpy as np

    result = encode(values)
    validate_features(result, len(values), "smoke")
    for i, key in enumerate(values):
        np.testing.assert_allclose(result[i], encode([key])[0], rtol=1e-4, atol=3e-5)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def cached_features(name, values, make_encoder, batch_size, directory, shard_size, check_independent):
    import numpy as np

    shards = []
    encoder = None
    for start in range(0, len(values), shard_size):
        keys = values[start:start + shard_size]
        target = directory / f"{name}-{start:05d}.npy"
        if target.exists():
            block = np.load(target, allow_pickle=False)
            validate_features(block, len(keys), target.name)
        else:
            if encoder is None:
                encoder = make_encoder()
                if check_independent:
                    assert_batch_matches_single(encoder, values[:min(batch_size, 4)])
            block = np.concatenate([encoder(keys[i:i + batch_size]) for i in range(0, len(keys), batch_size)])
            validate_features(block, len(keys), name)
            pending = target.with_suffix(".tmp")
            with pending.open("wb") as stream:
                np.save(stream, block, allow_pickle=False)
            pending.replace(target)
            print(f"{name} features {start + len(keys)}/{len(values)}", flush=True)
        shards.append(block)
    return np.concatenate(shards)


def run(args, train, test, raw_test):
    import numpy as np
    import sklearn
    import torch
    import transformers
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits

    for name, expected in ADAPTER_HASHES.items():
        verify_hash(args.adapter / name, expected)
    for name, expected in PROTEIN_HASHES.items():
        verify_hash(args.protein / name, expected)
    protein_files = dict(PROTEIN_HASHES)
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        protein_files[name] = digest(args.protein / name)
    protein_keys = [protein_key(row["sequence"]) for row in train + test]
    proteins = sorted(set(protein_keys), key=lambda key: (len(key), key))
    protein_index = {key: index for index, key in enumerate(proteins)}
    protein_lookup = [protein_index[key] for key in protein_keys]
    train_smiles = [row["reactant_smiles"] for row in train]
    raw_test_smiles = [row["reactant_smiles"] for row in raw_test]
    test_positions = [index for index, row in enumerate(raw_test) if row[RECORD_ID] != "23536"]
    torch.set_num_threads(args.jobs)
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The requested Apple Metal device is unavailable")
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                "transformers": transformers.__version__, "scikit_learn": sklearn.__version__}
    cache_design = {
        "runner_sha256": digest(Path(__file__)),
        "inputs": INPUT_HASHES,
        "adapter_files": ADAPTER_HASHES,
        "protein_files": protein_files,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "protein_batch_size": args.protein_batch_size,
        "smiles_batch_size": SMILES_BATCH_SIZE,
        "torch_cpu_threads": args.jobs,
        "unique_protein_inputs": len(proteins),
        "smiles_inputs_by_split": {"train": len(train_smiles), "raw_test": len(raw_test_smiles)},
        "versions": versions,
    }
    if args.smoke:
        validate_features(smiles_encoder(args.adapter)(train_smiles[:100]), 100, "SMILES smoke")
        assert_batch_matches_single(protein_encoder(args.protein, device), proteins[:4])
        print(json.dumps(cache_design, indent=2), flush=True)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predictions = args.output / "unikp_predictions.csv"
        manifest = args.output / "training_manifest.json"
        if manifest.exists():
            raise FileExistsError(f"Run already finished: {manifest}")
        if predictions.exists():
            raise FileExistsError(f"Prediction file already exists without a manifest: {predictions}")
        cache_dir = args.output / "features"
        cache_dir.mkdir(exist_ok=True)
        cache_metadata = cache_dir / "inputs.json"
        if cache_metadata.exists():
            if json.loads(cache_metadata.read_text()) != cache_design:
                raise ValueError("Feature cache settings differ from the current run")
        else:
            if any(cache_dir.iterdir()):
                raise ValueError("Feature cache has files but no matching inputs manifest")
            write_json(cache_metadata, cache_design)
        start = time.monotonic()
        @cache
        def get_smiles_encoder():
            return smiles_encoder(args.adapter)

        # The author's positional encoding depends on the original position inside
        # each 100-row batch. Keep rows in order, including the excluded test input.
        train_molecules = cached_features("smiles-train", train_smiles, get_smiles_encoder,
                                          SMILES_BATCH_SIZE, cache_dir, SMILES_BATCH_SIZE, False)
        test_molecules = cached_features("smiles-test", raw_test_smiles, get_smiles_encoder,
                                         SMILES_BATCH_SIZE, cache_dir, SMILES_BATCH_SIZE, False)
        get_smiles_encoder.cache_clear()
        molecules = np.concatenate((train_molecules, test_molecules[test_positions]))
        sequences = cached_features("protein", proteins, lambda: protein_encoder(args.protein, device),
                                    args.protein_batch_size, cache_dir, SHARD_SIZE, True)
        features = np.column_stack((molecules, sequences[protein_lookup]))
        labels = np.asarray([float(row[TARGET]) for row in train])
        encode_seconds = time.monotonic() - start

        model = ExtraTreesRegressor(n_estimators=1000, n_jobs=args.jobs, random_state=0)
        print(f"Fitting one UniKP ExtraTrees regressor on {len(train)} records", flush=True)
        start = time.monotonic()
        with threadpool_limits(limits=1):
            model.fit(features[:len(train)], labels)
            values = model.predict(features[len(train):])
        fit_seconds = time.monotonic() - start
        if values.shape != (len(test),) or not np.isfinite(values).all():
            raise ValueError("Incomplete or nonfinite UniKP predictions")
        predictions_tmp = predictions.with_suffix(".tmp")
        with predictions_tmp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "predicted_log10_kcat"])
            writer.writerows((row[RECORD_ID], float(value)) for row, value in zip(test, values, strict=True))
        status = {
            **cache_design,
            "encoder": "Rostlab/prot_t5_xl_uniref50, FP32, author truncation and residue mean without EOS",
            "molecule_encoder": "UniKP ChEMBL Transformer, author tokenization of raw complete reactant SMILES",
            "molecule_batching": "Preserved the author's separate train/test order and 100-row batches. "
                                 "The [H] input is encoded in place and excluded before prediction.",
            "train_records": len(train),
            "test_records": len(test),
            "excluded_test_record": {"record_id": "23536", "reactant_smiles": "[H]"},
            "ood_memberships": THRESHOLDS,
            "target": TARGET,
            "feature_count": int(features.shape[1]),
            "fits": 1,
            "regressor": type(model).__name__,
            "regressor_parameters": model.get_params(),
            "feature_stage_seconds": encode_seconds,
            "fit_and_predict_seconds": fit_seconds,
            "prediction_sha256": digest(predictions_tmp),
        }
        manifest_tmp = manifest.with_suffix(".tmp")
        write_json(manifest_tmp, status)
        predictions_tmp.replace(predictions)
        manifest_tmp.replace(manifest)
        print(json.dumps(status, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train", "test", "catpred-predictions"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--protein", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--protein-batch-size", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.jobs, args.protein_batch_size) < 1:
        parser.error("jobs and protein batch size must be positive")
    if not args.validate_only and (not args.adapter or not args.protein or (not args.smoke and not args.output)):
        parser.error("encoding requires --adapter and --protein, and fitting also requires --output")
    train, test, raw_test = validate_inputs(args)
    print(f"Verified {len(train)} trainval records, {len(test)} test IDs, and OOD membership {THRESHOLDS}", flush=True)
    if not args.validate_only:
        run(args, train, test, raw_test)


if __name__ == "__main__":
    main()
