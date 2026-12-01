"""Bounded device diagnosis using original DLKcat, never formal test labels."""
import argparse
import copy
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.downstream_evaluation.dlkcat_adapter import Encoder, DEFAULTS, make_model, model_inputs, set_seed
from experiments.downstream_evaluation.pipeline import digest, write_json


def diagnose(prepared, encoder_file, output):
    import pickle
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        report = {'platform': platform.platform(), 'torch': torch.__version__,
                  'mps_built': torch.backends.mps.is_built(), 'mps_available': torch.backends.mps.is_available(),
                  'cuda_available': torch.cuda.is_available(), 'purpose': 'training-input-only compatibility and timing; no benchmark results'}
        if not report['mps_available']:
            write_json(output / 'report.json', report)
            return report
        manifest = json.loads((Path(prepared) / 'manifest.json').read_text())
        entry = next(x for x in manifest['protocols'] if x['protocol'] == 'random' and x['split_seed'] == 11)
        if digest(entry['file']) != entry['sha256']:
            raise ValueError('Immutable split hash mismatch')
        data = pd.read_csv(entry['file'], keep_default_na=False, low_memory=False)
        # Prespecified sample selected solely from training partition, not validation or test.
        train = data.loc[data.split.eq('train')].head(32).copy()
        train[['record_id','split']].to_csv(output / 'training_diagnostic_ids.csv', index=False)
        with Path(encoder_file).open('rb') as stream:
            encoder = Encoder.from_state(pickle.load(stream))
        features, _ = encoder.transform(train[['record_id','sequence','substrate_smiles']])
        target = np.asarray(train.log10_label_value, dtype=np.float32) / np.log10(2)
        set_seed(101)
        initial = copy.deepcopy(make_model(encoder, DEFAULTS).state_dict())
        compatibility = {}
        for device in ('cpu','mps'):
            try:
                model = make_model(encoder, DEFAULTS).to(device)
                model.load_state_dict(initial)
                with torch.no_grad():
                    prediction = model.forward(model_inputs(model, features[0])).cpu().item()
                optimizer = torch.optim.Adam(model.parameters(), lr=DEFAULTS['lr'], weight_decay=DEFAULTS['weight_decay'])
                # Single-op warmup, then five passes; first full-shape pass may still compile kernels.
                def step(i):
                    optimizer.zero_grad()
                    y = model.forward(model_inputs(model, features[i]))
                    loss = torch.nn.functional.mse_loss(y, torch.tensor([[target[i]]], dtype=torch.float32, device=device))
                    loss.backward();optimizer.step()
                    return float(loss.item())
                step(0)
                timings=[]
                for repeat in range(5):
                    if device=='mps': torch.mps.synchronize()
                    started=time.perf_counter()
                    losses=[step(i) for i in range(32)]
                    if device=='mps': torch.mps.synchronize()
                    timings.append(time.perf_counter()-started)
                    if not np.isfinite(losses).all():raise ValueError('Nonfinite loss')
                compatibility[device]={'success':True,'initial_prediction_log2':prediction,'seconds_per_32_steps':timings,
                    'first_shape_pass_seconds':timings[0], 'warmed_median_seconds':float(np.median(timings[1:])),
                    'finite_gradients':all(p.grad is None or bool(torch.isfinite(p.grad).all().cpu()) for p in model.parameters()),
                    'deterministic_algorithms_enabled':torch.are_deterministic_algorithms_enabled()}
            except Exception as exc:
                compatibility[device]={'success':False,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()}
        report['dlkcat']=compatibility
        if all(compatibility[d]['success'] for d in ('cpu','mps')):
            report['warmed_cpu_seconds_divided_by_mps_seconds']=compatibility['cpu']['warmed_median_seconds']/compatibility['mps']['warmed_median_seconds']
            report['initial_prediction_absolute_difference_log2']=abs(compatibility['cpu']['initial_prediction_log2']-compatibility['mps']['initial_prediction_log2'])
        report['limitations']=['Only 32 training records, one shape-warmup pass and four warmed passes; not full-epoch timing',
            'No validation/test labels used, no formal model selected', 'GPU transfers and per-record scalar synchronization retained',
            'Cross-device numerical equivalence and reproducibility not established by a single forward comparison']
        write_json(output/'report.json',report)
        return report
    except Exception:
        (output/'failure.log').write_text(traceback.format_exc())
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir',required=True)
    parser.add_argument('--encoder-file',required=True)
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    print(json.dumps(diagnose(args.prepared_dir,args.encoder_file,args.output_dir),indent=2))
