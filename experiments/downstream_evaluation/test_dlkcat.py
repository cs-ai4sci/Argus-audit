"""DLKcat adapter parity, isolation, reproducibility and selection tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from experiments.downstream_evaluation.dlkcat_adapter import (
    DEFAULTS, UPSTREAM, Encoder, execute, load_source, load_trained_run, make_model, predict, set_seed, train_select,
)
from experiments.downstream_evaluation.pipeline import digest


def features():
    return pd.DataFrame({'record_id': ['a', 'b', 'c'], 'sequence': ['MAAAAA', 'MCCCCC', 'MGGGGG'],
                         'substrate_smiles': ['CCO', 'CC', 'O']})


class DLKcatTests(unittest.TestCase):
    def test_frozen_vocabulary_never_grows_on_heldout(self):
        encoder = Encoder().fit(features())
        before = encoder.state()
        heldout = pd.DataFrame({'record_id': ['heldout'], 'sequence': ['WWWWWW'], 'substrate_smiles': ['CBr']})
        encoded, counts = encoder.transform(heldout)
        self.assertEqual(encoder.state(), before)
        self.assertGreater(counts['heldout']['sequence_oov'], 0)
        self.assertGreater(counts['heldout']['fingerprint_oov'], 0)
        self.assertTrue(encoded[0][2].eq(0).all())
        with self.assertRaises(RuntimeError):
            encoder.fit(heldout)

    def test_no_label_input_to_feature_fit(self):
        with self.assertRaisesRegex(ValueError, 'only record_id'):
            Encoder().fit(features().assign(log10_label_value=100))

    def test_preprocessing_exactly_calls_original_functions(self):
        encoder = Encoder().fit(features())
        actual, _ = encoder.transform(features())
        # Clone the learned dictionaries into a fresh upstream module; no reimplementation of WL.
        source = load_source(UPSTREAM / 'preprocess_all.py', 'original_preprocessor_test')
        from collections import defaultdict
        from rdkit import Chem
        for name, vocab in encoder.vocabularies().items():
            setattr(source, name, defaultdict(lambda: 0, dict(vocab)))
        for row, encoded in zip(features().itertuples(index=False), actual):
            mol = Chem.AddHs(Chem.MolFromSmiles(row.substrate_smiles))
            atoms = source.create_atoms(mol)
            fp = source.extract_fingerprints(atoms, source.create_ijbonddict(mol), 2)
            np.testing.assert_array_equal(fp, encoded[0].numpy())
            np.testing.assert_array_equal(source.create_adjacency(mol), encoded[1].numpy())
            np.testing.assert_array_equal(source.split_sequence(row.sequence, 3), encoded[2].numpy())

    def test_original_forward_parity_and_frozen_unknown_embeddings(self):
        encoder = Encoder().fit(features())
        encoded, _ = encoder.transform(features())
        set_seed(101)
        actual = make_model(encoder, DEFAULTS)
        source = load_source(UPSTREAM / 'run_model.py', 'original_model_test')
        for name in ('dim', 'layer_gnn', 'window', 'layer_cnn', 'layer_output'):
            setattr(source, name, DEFAULTS[name])
        source.n_fingerprint = actual.embed_fingerprint.num_embeddings
        source.n_word = actual.embed_word.num_embeddings
        original = source.KcatPrediction()
        original.load_state_dict(actual.state_dict())
        for record in encoded:
            torch.testing.assert_close(original.forward(record), actual.forward(record), rtol=0, atol=0)
        loss = actual.forward(encoded[0]).sum()
        loss.backward()
        self.assertTrue(actual.embed_word.weight.grad[0].eq(0).all())
        self.assertTrue(actual.embed_fingerprint.weight.grad[0].eq(0).all())
        self.assertTrue(actual.embed_word.weight[0].eq(0).all())

    def test_validation_selection_reproducible_and_log_conversion(self):
        encoder = Encoder().fit(features())
        encoded, _ = encoder.transform(features())
        config = {**DEFAULTS, 'epochs': 3}
        weights, predictions = [], []
        for _ in range(2):
            set_seed(101)
            model = make_model(encoder, config)
            with tempfile.TemporaryDirectory() as tmp:
                selected = train_select(model, encoded, np.array([0., 1., -1.]), encoded, np.array([0., .5, -.5]), config, 101, tmp)
                history = [x['validation_metrics_log10']['rmse'] for x in selected['history']]
                self.assertEqual(selected['selected_epoch'], int(np.argmin(history)) + 1)
                self.assertAlmostEqual(selected['best_validation_rmse_log10'], min(history))
            weights.append(copy.deepcopy(model.state_dict()))
            predictions.append(predict(model, encoded))
            self.assertTrue(model.embed_word.weight[0].eq(0).all())
            with torch.no_grad():
                expected = np.array([model.forward(x).item() for x in encoded]) * np.log10(2)
            np.testing.assert_array_equal(predictions[-1], expected)
        for key in weights[0]:
            torch.testing.assert_close(weights[0][key], weights[1][key], rtol=0, atol=0)
        np.testing.assert_array_equal(*predictions)

    def test_invalid_structure_reports_record_id(self):
        encoder = Encoder().fit(features())
        bad = features().iloc[:1].assign(substrate_smiles='invalid_smiles')
        with self.assertRaisesRegex(ValueError, 'record_id.*a'):
            encoder.transform(bad)

    def test_missing_original_source_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, 'original DLKcat'):
                Encoder(source=tmp)

    def test_test_label_poisoning_cannot_change_training_or_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = pd.concat([features(), features().assign(record_id=['v1','t1','t2'])], ignore_index=True)
            data['original_index'] = range(len(data))
            data['split'] = ['train'] * 3 + ['val', 'test', 'test']
            data['log10_label_value'] = [0., 1., -1., .5, .25, -.25]
            data['label_value'] = np.power(10., data.log10_label_value)
            split = root / 'split.csv'
            configs = []
            for number in range(2):
                if number:
                    data.loc[data.split.eq('test'), 'log10_label_value'] = 10.
                    data['label_value'] = np.power(10., data.log10_label_value)
                data.to_csv(split, index=False)
                manifest = {'status': 'splits_verified', 'source_sha256': 'test_fixture',
                            'protocols': [{'file': str(split), 'protocol': 'random', 'split_seed': 11, 'sha256': digest(split)}]}
                (root / 'manifest.json').write_text(json.dumps(manifest))
                out = root / f'run{number}'
                execute(root, out, 'random', 11, 101, {'epochs': 2})
                encoder, model = load_trained_run(out)
                configs.append((model.state_dict(), json.loads((out / 'result.json').read_text()), pd.read_csv(out / 'test_predictions.csv')))
            for key in configs[0][0]:
                torch.testing.assert_close(configs[0][0][key], configs[1][0][key], rtol=0, atol=0)
            self.assertEqual(configs[0][1]['selected_epoch'], configs[1][1]['selected_epoch'])
            np.testing.assert_array_equal(configs[0][2].y_pred_log10, configs[1][2].y_pred_log10)
            self.assertEqual(list(configs[0][2].record_id), ['t1', 't2'])
            with self.assertRaises(FileExistsError):
                execute(root, root / 'run0', 'random', 11, 101, {'epochs': 2})


if __name__ == '__main__':
    unittest.main()
