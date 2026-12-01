"""Regression: even-sized populations must retain fractional medians in tables."""
import json
from pathlib import Path
import importlib.util
import sys
import pandas as pd


def test_fractional_medians_survive_summary_and_latex(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/build_construction_experiment_package.py'
    spec = importlib.util.spec_from_file_location('construction_builder', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cards = tmp_path / 'cards.csv'
    pd.DataFrame({'retained': [True, True, False], 'n_records': [7, 8, 100],
                  'n_unique_variants': [6, 7, 100], 'subset_id': ['a', 'b', 'excluded']}).to_csv(cards, index=False)
    schema = tmp_path / 'schema.json'
    schema.write_text(json.dumps({'mapped_fields': []}))
    row = mod.summarize_case(mod.ConstructionCase('example', 'Example', cards, 'Example'),
        {'artifacts': {'subset_cards': str(cards), 'schema_mapping': str(schema)},
         'metrics': {}, 'output_dir': str(tmp_path)})
    assert row['median_subset_records'] == 7.5
    assert row['median_unique_variants'] == 6.5
    latex = mod.make_latex_table(pd.DataFrame([row]))
    assert '7.5/8' in latex
    assert '6.5/7' in latex
