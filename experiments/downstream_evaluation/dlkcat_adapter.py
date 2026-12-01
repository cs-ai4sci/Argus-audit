"""Train the local upstream DLKcat architecture on immutable Argus assignments.

The upstream forward/preprocessing functions are imported unchanged. Only vocab
lifecycle, unknown embeddings, split handling, selection and reporting adapt.
"""
from __future__ import annotations
import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import random
import resource
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from experiments.downstream_evaluation.pipeline import check_assignment, digest, environment, metrics, write_json

UPSTREAM = PROJECT / 'data/raw/dlkcat/github/DLKcat/DeeplearningApproach/Code/model'
DEFAULTS = dict(radius=2, ngram=3, dim=20, layer_gnn=3, window=11, layer_cnn=3,
                layer_output=3, lr=.001, lr_decay=.5, decay_interval=10,
                weight_decay=.000001, epochs=50, threads=1, device='auto', cuda_memory_fraction=None)


def load_source(path, name):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Required original DLKcat source missing: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Vocabulary(dict):
    """0 is a frozen zero-vector OOV; learning IDs start at 1."""
    def __init__(self):
        super().__init__()
        self.learning = True
        self.unknown_lookups = 0

    def __missing__(self, key):
        if self.learning:
            value = len(self) + 1
            self[key] = value
            return value
        self.unknown_lookups += 1
        return 0


class Encoder:
    names = ('word_dict', 'atom_dict', 'bond_dict', 'fingerprint_dict', 'edge_dict')

    def __init__(self, radius=2, ngram=3, source=UPSTREAM):
        self.module = load_source(Path(source) / 'preprocess_all.py', 'argus_dlkcat_preprocess')
        self.radius, self.ngram = radius, ngram
        self.fitted = False
        for name in self.names:
            setattr(self.module, name, Vocabulary())

    def vocabularies(self):
        return {name: getattr(self.module, name) for name in self.names}

    def encode(self, sequence, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0 or '.' in smiles:
            raise ValueError('Invalid, empty or multicomponent substrate')
        if not sequence or len('-' + sequence + '=') < self.ngram:
            raise ValueError('Sequence too short for configured ngram')
        mol = Chem.AddHs(mol)
        module = self.module
        atoms = module.create_atoms(mol)
        bonds = module.create_ijbonddict(mol)
        fp = module.extract_fingerprints(atoms, bonds, self.radius)
        adjacency = module.create_adjacency(mol)
        words = module.split_sequence(sequence, self.ngram)
        if len(fp) != len(adjacency) or adjacency.shape != (len(fp), len(fp)):
            raise ValueError('Original WL preprocessing produced misaligned atom/adjacency order or count')
        return (torch.as_tensor(fp, dtype=torch.long), torch.as_tensor(adjacency, dtype=torch.float32),
                torch.as_tensor(words, dtype=torch.long))

    def transform(self, frame):
        if not self.fitted:
            raise RuntimeError('Fit training vocabulary before transforming heldout records')
        cache, encoded, failures, counts = {}, [], [], {}
        for row in frame[['record_id', 'sequence', 'substrate_smiles']].itertuples(index=False):
            try:
                key = (row.sequence, row.substrate_smiles)
                if key not in cache:
                    cache[key] = self.encode(*key)
                values = cache[key]
                encoded.append(values)
                counts[row.record_id] = {'fingerprint_oov': int(values[0].eq(0).sum()),
                                         'fingerprint_tokens': len(values[0]),
                                         'sequence_oov': int(values[2].eq(0).sum()),
                                         'sequence_tokens': len(values[2])}
            except Exception as exc:
                failures.append({'record_id': row.record_id, 'reason': f'{type(exc).__name__}: {exc}'})
        if failures:
            raise ValueError('DLKcat feature failures; no records removed: ' + json.dumps(failures))
        return encoded, counts

    def fit(self, train_features):
        if self.fitted:
            raise RuntimeError('An encoder cannot be refit or grow on heldout data')
        # Input table deliberately has no labels or metadata.
        required = ['record_id', 'sequence', 'substrate_smiles']
        if list(train_features.columns) != required:
            raise ValueError('Vocabulary fit accepts only record_id, sequence, substrate_smiles')
        failures = []
        for row in train_features.itertuples(index=False):
            try:
                self.encode(row.sequence, row.substrate_smiles)
            except Exception as exc:
                failures.append({'record_id': row.record_id, 'reason': f'{type(exc).__name__}: {exc}'})
        if failures:
            raise ValueError('Training feature failures; no records removed: ' + json.dumps(failures))
        for vocab in self.vocabularies().values():
            vocab.learning = False
        self.fitted = True
        return self

    def state(self):
        return {'radius': self.radius, 'ngram': self.ngram,
                'vocabularies': {k: dict(v) for k, v in self.vocabularies().items()},
                'oov': 'index 0; frozen zero vector; unknown keys never inserted'}

    @classmethod
    def from_state(cls, state):
        encoder = cls(state['radius'], state['ngram'])
        for name in cls.names:
            vocab = getattr(encoder.module, name)
            vocab.update(state['vocabularies'][name])
            vocab.learning = False
        encoder.fitted = True
        return encoder


def make_model(encoder, config, source=UPSTREAM):
    module = load_source(Path(source) / 'run_model.py', 'argus_original_dlkcat_model')
    for key in ('dim', 'layer_gnn', 'window', 'layer_cnn', 'layer_output'):
        setattr(module, key, config[key])
    module.n_fingerprint = len(encoder.module.fingerprint_dict) + 1
    module.n_word = len(encoder.module.word_dict) + 1
    model = module.KcatPrediction()
    # Embedding values for unknown tokens cannot learn from heldout inputs.
    for embedding in (model.embed_fingerprint, model.embed_word):
        embedding.padding_idx = 0
        with torch.no_grad():
            embedding.weight[0].zero_()
    return model


def set_seed(seed, threads=1):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def model_inputs(model, features):
    device = next(model.parameters()).device
    return features if device.type == 'cpu' else tuple(value.to(device) for value in features)


def update_progress(output, **values):
    """Replace a live status snapshot atomically; never touch historical results."""
    destination = Path(output) / 'progress.json'
    previous = json.loads(destination.read_text()) if destination.exists() else {}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values['peak_process_rss_mb'] = peak / (1024 ** 2 if sys.platform == 'darwin' else 1024)
    if torch.cuda.is_initialized():
        values['gpu_peak_allocated_mb'] = torch.cuda.max_memory_allocated() / 1024**2
        values['gpu_peak_reserved_mb'] = torch.cuda.max_memory_reserved() / 1024**2
    values['updated_at_utc'] = __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({**previous, **values}, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, destination)


def save_training_checkpoint(path, value):
    temporary = Path(str(path) + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def predict(model, features):
    model.eval()
    with torch.no_grad():
        # Avoid upstream __call__, which requires a target argument for inference.
        output = np.asarray([float(model.forward(model_inputs(model, x)).item()) for x in features]) * math.log10(2)
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite model predictions')
    return output


def train_select(model, train_features, train_y_log10, val_features, val_y_log10, config, seed, output):
    for values, features in ((train_y_log10, train_features), (val_y_log10, val_features)):
        if not len(features) or len(values) != len(features) or not np.isfinite(np.asarray(values, dtype=float)).all():
            raise ValueError('Training/validation targets must be finite and align one-to-one')
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    rng = np.random.RandomState(seed)
    train_y = np.asarray(train_y_log10, dtype=np.float32) / math.log10(2)
    best, best_epoch, state = float('inf'), None, None
    history = []
    for epoch in range(1, config['epochs'] + 1):
        started = time.perf_counter()
        if epoch % config['decay_interval'] == 0:
            optimizer.param_groups[0]['lr'] *= config['lr_decay']
        model.train()
        total_loss = 0.
        update_progress(output, status='running', phase='training', epoch=epoch,
                        total_epochs=config['epochs'], training_records_completed=0,
                        training_records_total=len(train_features))
        for position, index in enumerate(rng.permutation(len(train_features)), start=1):
            optimizer.zero_grad()
            prediction = model.forward(model_inputs(model, train_features[index]))
            target = torch.tensor([[train_y[index]]], dtype=torch.float32, device=prediction.device)
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            if position % 100 == 0:
                update_progress(output, training_records_completed=position,
                                epoch_elapsed_seconds=time.perf_counter() - started)
        update_progress(output, phase='validation', training_records_completed=len(train_features))
        validation = metrics(val_y_log10, predict(model, val_features))
        record = {'epoch': epoch, 'train_mse_log2': total_loss / len(train_features),
                  'validation_metrics_log10': validation, 'seconds': time.perf_counter() - started,
                  'learning_rate': optimizer.param_groups[0]['lr']}
        history.append(record)
        with (Path(output) / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        print(json.dumps({'epoch': epoch, 'val_rmse_log10': validation['rmse'], 'seconds': record['seconds']}), flush=True)
        if validation['rmse'] < best:
            best, best_epoch = validation['rmse'], epoch
            state = copy.deepcopy(model.state_dict())
            save_training_checkpoint(Path(output) / 'best_validation_checkpoint.pt', {
                'state_dict': state, 'config': config, 'selected_epoch': best_epoch,
                'validation_rmse_log10': best, 'scope': 'intermediate_validation_selected; no_test_evaluation'})
        save_training_checkpoint(Path(output) / 'last_training_checkpoint.pt', {
            'state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
            'numpy_rng_state': rng.get_state(), 'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_states': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'epoch': epoch, 'config': config, 'best_state_dict': state,
            'selected_epoch': best_epoch, 'best_validation_rmse_log10': best,
            'scope': 'epoch_boundary_recovery_state; no_test_evaluation'})
        update_progress(output, completed_epochs=epoch, last_validation_rmse_log10=validation['rmse'],
                        selected_epoch=best_epoch, best_validation_rmse_log10=best)
    model.load_state_dict(state)
    return {'selected_epoch': best_epoch, 'best_validation_rmse_log10': best, 'history': history}


def load_trained_run(run_dir):
    """Restore a trusted local run for label-free inference; verify source hashes."""
    root = Path(run_dir)
    run = json.loads((root / 'run_config.json').read_text())
    for name, expected in run['upstream_source_hashes'].items():
        if digest(UPSTREAM / name) != expected:
            raise ValueError('Original DLKcat source differs from trained checkpoint')
    with (root / 'encoder.pkl').open('rb') as stream:
        encoder = Encoder.from_state(pickle.load(stream))
    model = make_model(encoder, run['config'])
    checkpoint = torch.load(root / 'best_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return encoder, model


def execute(prepared_dir, output_dir, protocol, split_seed, training_seed, config, smoke=False,
            smoke_sizes=(32, 8, 8)):
    if set(config) - set(DEFAULTS):
        raise ValueError(f'Unsupported DLKcat configuration keys: {sorted(set(config) - set(DEFAULTS))}')
    config = {**DEFAULTS, **config}
    if any(type(config[k]) is not int or config[k] <= 0 for k in ('epochs', 'threads', 'ngram', 'dim', 'layer_gnn', 'layer_cnn', 'layer_output', 'decay_interval')):
        raise ValueError('Positive integer model dimensions, epochs and threads required')
    if any(type(config[k]) is not int or config[k] < 0 for k in ('radius', 'window')):
        raise ValueError('radius and window must be nonnegative integers')
    if any(not math.isfinite(config[k]) or config[k] <= 0 for k in ('lr', 'lr_decay')) or config['weight_decay'] < 0:
        raise ValueError('Invalid optimizer configuration')
    if config['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Supported devices: auto, cpu, cuda')
    fraction = config['cuda_memory_fraction']
    if fraction is not None and (not isinstance(fraction, (int, float)) or not 0 < fraction <= 1):
        raise ValueError('cuda_memory_fraction must be in (0, 1] or null')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        device = 'cuda' if config['device'] == 'auto' and torch.cuda.is_available() else 'cpu' if config['device'] == 'auto' else config['device']
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
        root = Path(prepared_dir)
        manifest = json.loads((root / 'manifest.json').read_text())
        if manifest['status'] != 'splits_verified':
            raise ValueError('Complete split validation before training')
        entries = [x for x in manifest['protocols'] if x['protocol'] == protocol and x['split_seed'] == split_seed]
        if len(entries) != 1:
            raise ValueError('Requested immutable split not found uniquely')
        entry = entries[0]
        if digest(entry['file']) != entry['sha256']:
            raise ValueError('Immutable split hash mismatch')
        data = pd.read_csv(entry['file'], keep_default_na=False, low_memory=False)
        check_assignment(data, data.split)
        if not np.allclose(np.log10(pd.to_numeric(data.label_value)), pd.to_numeric(data.log10_label_value), atol=5.1e-9, rtol=0):
            raise ValueError('Unexpected target transformation')
        parts = [data.loc[data.split.eq(s)].copy() for s in ('train', 'val', 'test')]
        if smoke:
            # Subsets are a code/resource smoke test, never benchmark performance.
            parts = [p.head(n).copy() for p, n in zip(parts, smoke_sizes)]
        train, val, test = parts
        if any(len(p) == 0 for p in parts):
            raise ValueError('Empty selected split')
        run = {'model': 'dlkcat', 'protocol': protocol, 'split_seed': split_seed, 'training_seed': training_seed,
               'scope': 'smoke_test_subsets_NOT_benchmark_result' if smoke else 'full_records_training_run',
               'config': config, 'effective_device': device, 'source_sha256': manifest['source_sha256'], 'split_sha256': entry['sha256'],
               'upstream_source_hashes': {name: digest(UPSTREAM / name) for name in ('run_model.py', 'preprocess_all.py')},
               'adapter_sha256': digest(__file__), 'environment': environment(),
               'counts': dict(zip(('train', 'val', 'test'), map(len, parts))),
               'full_split_counts': data.split.value_counts().to_dict(),
               'model_selection': 'minimum validation RMSE; test evaluated only after checkpoint selection',
               'training_target': 'log2(kcat); original architecture', 'evaluation_target': 'log10(kcat in s^-1)',
               'changes_from_upstream': ['train-only vocabularies, reserved frozen-zero OOV index',
                    'labels excluded from feature fit and prediction APIs', 'call unchanged forward directly to avoid label-requiring __call__',
                    'deterministic seeds and val-only best checkpoint, test once at end', 'source JSON inputs with record IDs instead of archive features']}
        write_json(out / 'run_config.json', run)
        update_progress(out, status='running', phase='feature_encoding', epoch=0,
                        completed_epochs=0, total_epochs=config['epochs'],
                        protocol=protocol, split_seed=split_seed, training_seed=training_seed)
        (out / 'adapter_source.py').write_text(Path(__file__).read_text())
        pd.concat(parts)[['record_id', 'original_index', 'split']].to_csv(out / 'selected_records.csv', index=False)
        set_seed(training_seed, config['threads'])
        if device == 'cuda' and fraction is not None:
            torch.cuda.set_per_process_memory_fraction(fraction)
        encoding_started = time.perf_counter()
        features = ['record_id', 'sequence', 'substrate_smiles']
        encoder = Encoder(config['radius'], config['ngram']).fit(train[features])
        with (out / 'encoder.pkl').open('xb') as stream:
            pickle.dump(encoder.state(), stream)
        encoded, oov_rows = [], []
        for side, part in zip(('train', 'val', 'test'), parts):
            values, counts = encoder.transform(part[features])
            encoded.append(values)
            oov_rows.extend({'record_id': key, 'split': side, **value} for key, value in counts.items())
        pd.DataFrame(oov_rows).to_csv(out / 'oov_by_record.csv', index=False)
        encoding_seconds = time.perf_counter() - encoding_started
        model = make_model(encoder, config).to(device)
        # The selection API receives no test inputs or test targets.
        selected = train_select(model, encoded[0], train.log10_label_value, encoded[1], val.log10_label_value,
                                config, training_seed, out)
        checkpoint = {'state_dict': model.state_dict(), 'config': config,
                      'n_fingerprint': model.embed_fingerprint.num_embeddings, 'n_word': model.embed_word.num_embeddings,
                      'selected_epoch': selected['selected_epoch'], 'split_sha256': entry['sha256']}
        torch.save(checkpoint, out / 'best_model.pt')
        update_progress(out, phase='final_test_evaluation')
        prediction = predict(model, encoded[2])
        result = test[['record_id', 'original_index', 'log10_label_value']].copy().rename(columns={'log10_label_value': 'y_true_log10'})
        result['y_pred_log10'] = prediction
        for key in ('model', 'protocol', 'split_seed', 'training_seed', 'scope'):
            result[key] = run[key]
        result.to_csv(out / 'test_predictions.csv', index=False)
        report = {**run, 'status': 'completed', 'selected_epoch': selected['selected_epoch'],
                  'best_validation_rmse_log10': selected['best_validation_rmse_log10'],
                  'test_metrics_log10': metrics(test.log10_label_value, prediction),
                  'encoding_seconds': encoding_seconds, 'total_seconds': time.perf_counter() - started,
                  'epoch_seconds': [x['seconds'] for x in selected['history']],
                  'test_id_sha256': __import__('hashlib').sha256('\n'.join(test.record_id).encode()).hexdigest()}
        write_json(out / 'result.json', report)
        update_progress(out, status='completed', phase='completed', total_seconds=report['total_seconds'])
        return report
    except Exception:
        (out / 'failure.log').write_text(traceback.format_exc())
        update_progress(out, status='failed', phase='failed', failure_log='failure.log')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--output-dir', required=True, help='Must be a new directory')
    parser.add_argument('--protocol', choices=['random', 'sequence_disjoint', 'matched_random', 'multi_constraint'], required=True)
    parser.add_argument('--split-seed', type=int, default=11)
    parser.add_argument('--training-seed', type=int, default=101)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'configs/dlkcat.json'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    report = execute(args.prepared_dir, args.output_dir, args.protocol, args.split_seed, args.training_seed,
                     json.loads(Path(args.config).read_text()), smoke=args.smoke)
    print(json.dumps({k: report[k] for k in ('status', 'scope', 'counts', 'selected_epoch', 'total_seconds')}))


if __name__ == '__main__':
    main()
