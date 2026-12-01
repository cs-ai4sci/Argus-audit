"""Read-only repository/data preflight; writes a new auditable JSON report."""
from pathlib import Path
import argparse
import importlib.util
import io
import json
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.downstream_evaluation.pipeline import digest, environment, load_dataset, write_json
from scripts.prepare_dlkcat_dataset import load_official_records, build_argus_dataframe, load_sabio_lookup


def require_unikp_assets(root, prot_t5):
    root, prot_t5 = Path(root), Path(prot_t5)
    required = [root / 'UniKP_Kcat.py', root / 'vocab.pkl', root / 'trfm_12_23000.pkl',
                prot_t5 / 'config.json', prot_t5 / 'spiece.model']
    missing = [str(p) for p in required if not p.is_file()]
    if not any((prot_t5 / name).is_file() for name in ('pytorch_model.bin', 'model.safetensors', 'pytorch_model.bin.index.json', 'model.safetensors.index.json')):
        missing.append(str(prot_t5 / '<ProtT5 pretrained encoder weights or shard index>'))
    if missing:
        raise FileNotFoundError('UniKP blocked: required encoder artifacts missing: ' + ', '.join(missing))
    if importlib.util.find_spec('transformers') is None:
        raise ImportError('UniKP blocked: transformers is not installed')
    # File presence alone is insufficient to authenticate or load weights.
    return {'status': 'files_present_only', 'requires': 'load/checksum/provenance/ID alignment validation before training'}


def audit(project):
    p = Path(project)
    raw_root = p / 'data/raw/dlkcat/github/DLKcat'
    data_root = raw_root / 'DeeplearningApproach/Data'
    dataset = p / 'data/processed/dlkcat/dlkcat_argus.csv'
    df = load_dataset(dataset)
    raw_file = data_root / 'database/Kcat_combination_0918_wildtype_mutant.json'
    raw = json.loads(raw_file.read_text())
    rebuilt = build_argus_dataframe(load_official_records(raw_root), load_sabio_lookup(raw_root), 1234)
    original = json.loads((data_root / 'database/Kcat_combination_0918.json').read_text())
    with zipfile.ZipFile(data_root / 'input.zip') as archive:
        archive_y = np.load(io.BytesIO(archive.read('input/regression.npy'))).ravel()
    proteins = p / 'data/raw/unikp/github/UniKP/prot_t5_xl_uniref50'
    try:
        unikp = require_unikp_assets(p / 'data/raw/unikp/github/UniKP', proteins)
    except (ImportError, FileNotFoundError) as exc:
        unikp = {'status': 'blocked', 'reason': str(exc)}
    historical = p / 'outputs/downstream/dlkcat/downstream_metrics.csv'
    return {
        'phase': 'repository_audit', 'dataset_sha256': digest(dataset), 'raw_sha256': digest(raw_file),
        'records': len(df), 'splits': df.split.value_counts().to_dict(), 'units': df.label_unit.value_counts().to_dict(),
        'source_raw_records': len(raw), 'raw_zero_values': sum(float(x['Value']) == 0 for x in raw),
        'raw_negative_values': sum(float(x['Value']) < 0 for x in raw),
        'raw_multicomponent_smiles': sum('.' in x['Smiles'] for x in raw),
        'reconstruction_mismatches': {c: int((df[c].astype(str) != rebuilt[c].astype(str)).sum()) for c in ('record_id','original_index','sequence','substrate_smiles','split')},
        'label_reconstruction_max_abs_error': float(np.max(np.abs(df.label_value - rebuilt.label_value))),
        'log10_max_abs_error': float(np.max(np.abs(np.log10(df.label_value) - df.log10_label_value))),
        'archive_labels_n': len(archive_y), 'archive_log2_max_abs_error': float(np.max(abs(archive_y - np.log2(df.label_value)))),
        'raw_versions_sequence_differences': sum(x['Sequence'] != y['Sequence'] for x,y in zip(original,raw)),
        'missing_metadata': {c: int(df[c].eq('').sum()) for c in ('source_pmid','source_doi','uniprot_id','ph','temperature_c','assay_method')},
        'historical_metrics_sha256': digest(historical), 'historical_metrics_status': 'not_regenerated; no source hash in historical downstream report',
        'environment': environment(), 'unikp_preflight': unikp,
        'dlkcat': {'source_present': (raw_root / 'DeeplearningApproach/Code/model/run_model.py').is_file(),
                   'status': 'requires_train_only_preprocessor_and_val_only_selection_adapter; not_trained'},
        'all_scientific_claims': 'repository readiness only; no new model performance conclusions',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.')
    parser.add_argument('--output', required=True, help='New JSON path; never overwrites')
    args = parser.parse_args()
    write_json(args.output, audit(args.project))
