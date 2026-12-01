#!/usr/bin/env python3
"""Read-only archive verification of construction counts and archived S5 metrics.

Uses only the Python standard library. Does not fit models or change archive files.
Writes checks and recomputed CSV tables to the separate validation directory.
"""
from __future__ import annotations
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics

CASES = ('dlkcat_kcat', 'unikp_km', 'catpred_kcat', 'catpred_km', 'mpek_km_adaptation')
COHORTS = ('Original pooled table', 'Size-matched random subsets', 'Argus condition-controlled subsets')
ROOT = 'results/condition_controlled_construction'


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def quantile(values, q):
    a = sorted(values)
    pos = (len(a) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def iqr(values):
    return quantile(values, .75) - quantile(values, .25)


def finite(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(archive, summary_file=None):
    checks, table4, table5 = [], [], []
    def check(name, ok, detail):
        checks.append({'check': name, 'passed': bool(ok), 'detail': detail})
    summary = {r['case_id']: r for r in read_csv(summary_file or archive / ROOT / 'paper_summary/condition_controlled_construction_summary.csv')}
    diagroot = archive / ROOT / 'non_circular_seed_20260706'
    unit_rows = read_csv(diagroot / 'non_circular_quality_unit_metrics.csv')
    diag = {(r['case_id'], r['cohort']): r for r in read_csv(diagroot / 'non_circular_quality_summary.csv')}
    paper = {r['case_id']: r for r in read_csv(diagroot / 'non_circular_quality_paper_summary.csv')}
    unit_groups = collections.defaultdict(list)
    for row in unit_rows:
        unit_groups[(row['case_id'], row['cohort'])].append(row)
    for case in CASES:
        result = archive / ROOT / ('paper_' + case)
        canonical = read_csv(archive / 'data/processed/condition_controlled_construction' / ('paper_' + case) / 'canonical_construction_table.csv')
        retained = read_csv(result / 'condition_controlled_subsets.csv')
        cards = read_csv(result / 'condition_controlled_subset_cards.csv')
        chosen_cards = {r['subset_id']: r for r in cards if r['retained'].lower() == 'true'}
        groups = collections.defaultdict(list)
        for row in retained:
            groups[row['subset_id']].append(row)
        sizes = [len(rows) for rows in groups.values()]
        expected = summary[case]
        values = {'input_records': len(canonical), 'retained_records': len(retained), 'retained_subsets': len(groups),
                  'record_retention_rate': len(retained) / len(canonical), 'median_subset_records': statistics.median(sizes), 'max_subset_records': max(sizes),
                  'median_unique_variants': statistics.median(int(r['n_unique_variants']) for r in chosen_cards.values())}
        for name, value in values.items():
            # Historical summary retention is stored to six decimal places.
            ok = abs(value - float(expected[name])) <= 5.01e-7 if name == 'record_retention_rate' else close(value, expected[name])
            check(case + '/S4/' + name, ok, {'recomputed': value, 'archived': expected[name]})
        canonical_ids = collections.Counter(r['record_id'] for r in canonical)
        retained_ids = collections.Counter(r['record_id'] for r in retained)
        check(case + '/retained_record_membership', all(n <= canonical_ids[k] for k, n in retained_ids.items()), 'All retained record IDs occur in the canonical input with sufficient multiplicity.')
        check(case + '/retained_subset_cards', set(groups) == set(chosen_cards), {'row_subsets': len(groups), 'retained_cards': len(chosen_cards)})
        errors = []
        for sid, rows in groups.items():
            card = chosen_cards.get(sid, {})
            variants = len({r.get(card.get('variant_field', 'sequence'), '') for r in rows})
            numeric = sum(finite(r['label_value']) is not None for r in rows)
            if not (len(rows) == int(card.get('n_records', -1)) and variants == int(card.get('n_unique_variants', -1)) and numeric == int(card.get('numeric_label_records', -1)) and len(rows) >= 6 and variants >= 3 and numeric == len(rows)):
                errors.append(sid)
        check(case + '/subset_card_counts_and_thresholds', not errors, {'mismatching_subset_ids': errors[:20], 'mismatch_count': len(errors)})
        table4.append({'case_id': case, **values})
        # Recalculate Original/Argus label IQR and non-degeneracy from records.
        raw_unit_map = {'Original pooled table': {'pooled': canonical}, 'Argus condition-controlled subsets': groups}
        for cohort, record_groups in raw_unit_map.items():
            archived_units = unit_groups[(case, cohort)]
            transform = {u['label_transform'] for u in archived_units}
            check(case + '/' + cohort + '/single_label_transform', len(transform) == 1, sorted(transform))
            transform = next(iter(transform))
            def labels(rows):
                vals = [finite(r['label_value']) for r in rows]
                vals = [v for v in vals if v is not None]
                if transform == 'log10_positive_raw':
                    vals = [math.log10(v) for v in vals if v > 0]
                return vals
            threshold = .05 * iqr(labels(canonical))
            computed = []
            for sid, rows in record_groups.items():
                vals = labels(rows)
                spread = iqr(vals)
                nondeg = len(vals) >= 5 and len({round(v, 6) for v in vals}) >= 3 and spread >= threshold
                computed.append((sid, spread, nondeg))
            observed = diag[(case, cohort)]
            check(case + '/' + cohort + '/IQR_from_records', close(statistics.median(x[1] for x in computed), observed['median_label_iqr']), 'Linear 25th/75th quantiles, median across subsets; Original is one pooled unit.')
            check(case + '/' + cohort + '/nondegeneracy_from_records', close(statistics.mean(int(x[2]) for x in computed), observed['nondegenerate_label_unit_rate']), 'At least 5 finite labels, at least 3 unique labels rounded to 6 decimals, IQR at least 5% of original IQR.')
            check(case + '/' + cohort + '/nondegeneracy_threshold', all(close(threshold, u['label_iqr_threshold']) for u in archived_units), {'recomputed_threshold': threshold})
        # Random cohort: aggregate archived unit metrics within each repeat,
        # then take the median across repeats, matching the calculation script.
        for cohort in COHORTS:
            repeats = collections.defaultdict(list)
            for row in unit_groups[(case, cohort)]:
                repeats[row['replicate']].append(row)
            nondeg = statistics.median(statistics.mean(r['nondegenerate_label_unit'].lower() == 'true' for r in rows) for rows in repeats.values())
            spread = statistics.median(statistics.median(float(r['label_iqr']) for r in rows) for rows in repeats.values())
            observed = diag[(case, cohort)]
            check(case + '/' + cohort + '/unit_metric_aggregation', close(nondeg, observed['nondegenerate_label_unit_rate']) and close(spread, observed['median_label_iqr']), {'replicates': len(repeats), 'nondegenerate_rate': nondeg, 'median_label_iqr': spread})
            if cohort == 'Size-matched random subsets':
                check(case + '/random_repeat_count', len(repeats) == 50, {'replicates': len(repeats)})
            table5.append({'case_id': case, 'cohort': cohort, 'nondegenerate_label_unit_rate': nondeg, 'median_label_iqr': spread, 'shortcut_baseline_r2_from_archived_summary': observed['shortcut_baseline_r2']})
        formatted = {
            'nondegenerate_rate': ' / '.join(f"{float(diag[(case, c)]['nondegenerate_label_unit_rate']):.0%}" for c in COHORTS),
            'label_iqr': ' / '.join(f"{float(diag[(case, c)]['median_label_iqr']):.2f}" for c in COHORTS),
            'shortcut_r2': ' / '.join(f"{float(diag[(case, c)]['shortcut_baseline_r2']):.2f}" for c in COHORTS),
        }
        check(case + '/S5_paper_display', all(formatted[k] == paper[case][k] for k in formatted), formatted)
    totals = {k: sum(r[k] for r in table4) for k in ['input_records', 'retained_records', 'retained_subsets']}
    check('S4_manuscript_totals', totals == {'input_records': 117470, 'retained_records': 20635, 'retained_subsets': 1427}, totals)
    return checks, table4, table5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    release = Path(__file__).resolve().parents[2]
    parser.add_argument('--archive-root', type=Path, default=release / 'archive')
    parser.add_argument('--validation-dir', type=Path, default=release / 'validation')
    parser.add_argument('--summary-file', type=Path, help='Explicit corrected summary; default checks the unchanged historical summary')
    args = parser.parse_args()
    report = {'archive_root': str(args.archive_root.resolve()), 'scope': 'S4 recomputed from canonical/retained/cards; S5 Original/Argus IQR and non-degeneracy from records; all cohort unit metric aggregation; S5 display formatting.',
              'limits': ['Shortcut models are not rerun; shortcut R2 is checked only against the archived paper display.', 'Random cohort label statistics are aggregated from archived unit metrics; random sample memberships are not reconstructed.', 'This validates result tables, not upstream data provenance or exact code-version identity.']}
    try:
        checks, table4, table5 = verify(args.archive_root, args.summary_file)
        report["summary_file"] = str(args.summary_file) if args.summary_file else "historical_archive_default"
        report.update({'passed': all(c['passed'] for c in checks), 'check_count': len(checks), 'failed_count': sum(not c['passed'] for c in checks), 'checks': checks})
    except Exception as exc:
        report.update({'passed': False, 'error': f'{type(exc).__name__}: {exc}'})
        table4, table5 = [], []
    args.validation_dir.mkdir(parents=True, exist_ok=True)
    (args.validation_dir / 'construction_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if table4:
        write_csv(args.validation_dir / 'construction_table_s4_recomputed.csv', table4)
        write_csv(args.validation_dir / 'construction_table_s5_recomputed.csv', table5)
    print(json.dumps({k: report.get(k) for k in ['passed', 'check_count', 'failed_count', 'error']}, ensure_ascii=False))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
