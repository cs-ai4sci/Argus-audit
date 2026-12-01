"""Generate tables, conservative plots and a report from completed real runs only."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ['random', 'sequence_disjoint', 'matched_random', 'multi_constraint']
LABELS = ['Random', 'Sequence\ndisjoint', 'Matched\nRandom', 'Multi\nconstraint']


def generate(root):
    root = Path(root)
    if not (root / 'hashed_ridge/report.json').exists():
        raise ValueError('No completed Ridge report; no figures from pending results')
    out = root / 'paper_ready_partial'
    out.mkdir(exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', str(out / 'mpl_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.linewidth': .7,
                         'lines.linewidth': 1.1, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    diagnostics = pd.read_csv(root / 'table1_protocol_diagnostics.csv')
    performance = pd.read_csv(root / 'hashed_ridge/per_run_metrics.csv')
    aggregate = pd.read_csv(root / 'hashed_ridge/table2_performance.csv').set_index('protocol').loc[ORDER]
    diagnostics.to_csv(out / 'table1_protocol_diagnostics.csv', index=False)
    aggregate.to_csv(out / 'table2_performance.csv')
    pd.DataFrame([{'protocol': p, 'dlkcat_rmse': 'NA', 'unikp_rmse': 'NA', 'difference': 'NA',
                   'ranking': 'NA', 'reason': 'DLKcat not adapted/trained; UniKP missing ProtT5/dependency'} for p in ORDER]).to_csv(out / 'table3_ranking_NOT_EVALUATED.csv', index=False)
    captions = []
    def save(fig, name, caption):
        fig.tight_layout()
        for extension in ('pdf', 'png'):
            fig.savefig(out / f'{name}.{extension}', dpi=300, bbox_inches='tight')
        plt.close(fig)
        captions.append(f'**{name}.** {caption}')
    common = ('Protocols generally use different test records. Error bars show sample SD over five split seeds; '
              'Ridge has one deterministic fit per split. Matched Random matches multi retained records, sizes and 0.5-log10 label-bin counts; '
              'it does not remove OOD differences. Reconstructed seed 1234 is excluded from repeated-split summaries.')
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    x = np.arange(4)
    for ax, metric, label in zip(axes, ('rmse', 'r2'), ('RMSE (log10 kcat)', 'R² (log10 kcat)')):
        ax.errorbar(x, aggregate[metric + '_mean'], yerr=aggregate[metric + '_std'], fmt='o', capsize=3, color='#3c6382')
        ax.set(xticks=x, xticklabels=LABELS, ylabel=label)
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'figure1_model_performance', 'Actual Hashed Ridge diagnostic results only; DLKcat and UniKP are not evaluated. ' + common)
    repeated = diagnostics[diagnostics.split_seed.ne(1234)]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    for ax, column, title in zip(axes, ('sequence_overlap_pairs', 'substrate_overlap_pairs'), ('Exact sequence', 'Exact substrate')):
        grouped = repeated.groupby('protocol')[column].agg(['mean', 'std']).loc[ORDER]
        ax.errorbar(x, grouped['mean'], yerr=grouped['std'], fmt='o', capsize=3, color='#51876c')
        ax.set(xticks=x, xticklabels=LABELS, ylabel='Cross-split record pairs', title=title)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'figure2_scientific_dependencies', 'Complete pair counts summed over train–val, train–test and val–test. Counts depend on split sizes. Homology/real campaign/structural similarity are NA. ' + common)
    merged = performance[performance.role.eq('independent_split_repeat')].merge(repeated, on=['protocol', 'split_seed'])
    merged['sequence_cross_pair_rate'] = merged.sequence_overlap_pairs / (merged.train * merged.val + merged.train * merged.test + merged.val * merged.test)
    merged.to_csv(out / 'figure3_source_values.csv', index=False)
    fig, ax = plt.subplots(figsize=(4.1, 3.0))
    for p, label in zip(ORDER, LABELS):
        part = merged[merged.protocol.eq(p)]
        ax.scatter(part.sequence_cross_pair_rate, part.rmse, label=label.replace('\n', ' '), s=22)
    ax.set(xlabel='Exact-sequence cross-pair rate', ylabel='RMSE (log10 kcat)')
    ax.legend(frameon=False, fontsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'figure3_dependency_performance', 'Exploratory association of observed sequence dependencies and Ridge performance; no causal or significance claim. Rate denominator is the number of all cross-split record pairs. ' + common)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9))
    for ax, column, label in zip(axes, ('retention_rate', 'test_coverage', 'label_distribution_shift_wasserstein'), ('Retention rate', 'Test / full dataset', 'Label shift (Wasserstein)')):
        grouped = repeated.groupby('protocol')[column].agg(['mean', 'std']).loc[ORDER]
        ax.errorbar(x, grouped['mean'], yerr=grouped['std'], fmt='o', capsize=3, color='#a76b49')
        ax.set(xticks=x, xticklabels=LABELS, ylabel=label)
        if column == 'retention_rate':
            ax.set_ylim(0, 1.05)
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'figure4_retention_shift', 'All records retained; multi targets 80/10/10 but a 15,448-record component forces 15,448/695/695. Label shift is train–test Wasserstein distance in log10 space. ' + common)
    (out / 'captions.md').write_text('\n\n'.join(captions) + '\n')
    rules = []
    for path in sorted((root / 'splits').glob('*_diagnostics.json')):
        diag = json.loads(path.read_text())
        for item in diag['policy_reaudit']:
            rules.append({'protocol': diag['protocol'], 'split_seed': diag['split_seed'],
                **{k: v for k, v in item.items() if k != 'verification'},
                'verdict': item['verification']['verdict'], 'verification_complete': item['verification']['verification_complete']})
    pd.DataFrame(rules).to_csv(out / 'constraint_reaudit.csv', index=False)
    table = aggregate[['rmse_mean', 'rmse_std', 'r2_mean', 'r2_std', 'n_split_repetitions']]
    # Keep reporting usable in the verified environment without optional tabulate.
    markdown_table = '| Protocol | RMSE mean | RMSE SD | R² mean | R² SD | Splits |\n|---|---:|---:|---:|---:|---:|\n'
    for protocol, row in table.iterrows():
        markdown_table += f'| {protocol} | {row.rmse_mean:.6f} | {row.rmse_std:.6f} | {row.r2_mean:.6f} | {row.r2_std:.6f} | {int(row.n_split_repetitions)} |\n'
    writeup = f'''# Downstream evaluation — staged implementation report

Run directory: `{root.resolve()}`. Actual calculations only; no paper source modified.

## Executed and verified

- Phase 1 repository audit: see `experiments/downstream_evaluation/REPOSITORY_AUDIT.md` and `outputs/downstream_evaluation/phase1_20261031/repository_audit.json`.
- Phase 2: 21 saved assignments: reconstructed Random seed 1234 plus 4 protocols × 5 independent split seeds (11/22/33/44/55). All have train/val/test, stable record IDs and original indices.
- Both enabled multi rules (normalized exact sequence and canonical exact substrate) independently verified on all three boundaries for each of five splits; sequence-disjoint also verified on all three boundaries. Fresh Argus `verify_policy` reads the saved CSV. This is policy-scoped re-audit, not a certification of all audit rules or absence of leakage.
- All 16,838 records retained, none unassigned. Random and sequence-disjoint have 13,470/1,684/1,684 records; multi and matched random have 15,448/695/695. Largest component makes 80/10/10 infeasible for the declared multi rules. No campaign proxy silently enforced.
- Phase 3: 21 actual Ridge fits, unchanged legacy HashedRidge (alpha=3, 32768 features); validation excluded from fitting. Each saved prediction has one ID, y_true/y_pred, protocol, split seed, and training seed. Serialized model and validation/test metrics saved per run.
- Training seeds requested=[101,202,303], actual=[101] because legacy Ridge has no training randomness (internal random_state=0 unchanged). Never treat duplicated deterministic fits as independent repetitions. Reconstructed reference result is excluded from 5-split means.

{markdown_table}

Full precision metrics, split SD and conditional Student-t 95% CIs are in table2; CSV retains full floating-point outputs. PNG error bars show split SD. CIs describe seeded split variation on this dataset, not population or benchmark uncertainty.

## Pending or blocked

- Phase 4 DLKcat: original source exists, but unified train-only-vocabulary/OOV and val-checkpoint adapter not implemented; no full or smoke neural training performed. CPU only in current checked environment; do not substitute diagnostic results for DLKcat.
- Phase 5 UniKP: missing ProtT5 encoder/tokenizer and transformers; unified adaptation not implemented. Existing SMILES weights and ExtraTrees source are available. Upstream fitted kcat weights must not be reused on this benchmark as a new training run.
- Phases 6–7: Ridge descriptive summaries and four PDF/PNG figures provided; cross-architecture comparison/ranking is not evaluated (table3 explicitly NA). No claims for DLKcat or UniKP protocol sensitivity, performance changes, or ranking.
- Sequence homology clusters, actual campaigns and exhaustive sequence/structure similarity remain NA with reasons in every diagnostic JSON/CSV; no missing measurement is counted as zero. These measurements are future work, not enabled constraints.

## Scientific interpretation

RQ1–2: Ridge estimates vary across the implemented protocols (values above); this is an association under changed train/test composition. Multi here explicitly differs from the historical sequence+campaign-proxy protocol. Comparing these numbers to historical metrics is inappropriate without aligning both dataset snapshots and training exposure.

RQ3–4: cannot answer before real DLKcat and UniKP training. RQ5: figure3 is exploratory dependency–performance association only. Cross-split similarity is not automatically leakage; performance differences are not causal leakage effects. This multi policy is an author-defined evaluation target, not the unique correct benchmark.

Matched Random uses reference per-side label bins for predeclared composition control. Labels are not supplied as predictor features or used to choose models. Its test records need not coincide with multi test records. Any future paired analysis must first intersect and align actual record IDs; do not call split-seed pairing record-level pairing.

## Reproduction

Use the commands in `experiments/downstream_evaluation/README.md`, with a new output directory. Do not rerun into this run directory. No original scripts, datasets, historical results, notes or manuscript content were overwritten. Failures are retained in failure.log; hash mismatches and reused output paths raise errors.
'''
    (out / 'experiment_report.md').write_text(writeup)
    print(out.resolve())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True)
    generate(p.parse_args().run_dir)
