"""
Sample enzyme kinetic parameter dataset for Argus testing.

This synthetic dataset simulates a typical enzyme ML benchmark with
known leakage patterns across train/test splits.
"""

import pandas as pd
import numpy as np

# Reproducible
np.random.seed(42)

N_TRAIN = 300
N_TEST = 100

def generate_data(n, split_label, start_idx):
    records = []
    for i in range(n):
        idx = start_idx + i
        enzyme_id = f"ENZ{idx % 20:04d}"  # 20 enzyme families
        records.append({
            "record_id": f"R{split_label}_{idx:04d}",
            "uniprot_id": f"P{10000 + (idx % 20):05d}",
            "enzyme_name": f"enzyme_{idx % 20}",
            "sequence": f"{'MKTA'}{''.join(np.random.choice(list('ACDEFGHIKLMNPQRSTVWY'), 100))}",
            "ec_number": f"1.1.{idx % 20}",
            "organism": np.random.choice(["E.coli", "S.cerevisiae", "H.sapiens", "B.subtilis"]),
            "substrate_name": np.random.choice(["glucose", "fructose", "ATP", "NADH", "pyruvate"]),
            "substrate_smiles": np.random.choice([
                "C(C1C(C(C(O1)O)O)O)O",  # glucose-like
                "C1=CC=C(C=C1)O",         # different scaffold
                "CC(C(=O)O)N",            # amino acid-like
            ]),
            "reaction_smarts": f"[C:1]>>[O:1]",
            "ph": np.random.choice([6.0, 6.5, 7.0, 7.5, 8.0]),
            "temperature": np.random.choice([25, 30, 37, 42]),
            "buffer": np.random.choice(["PBS", "Tris-HCl", "HEPES"]),
            "assay_method": np.random.choice(["spectrophotometric", "fluorometric", "HPLC"]),
            "kcat_value": round(np.random.lognormal(1, 1), 2),
            "km_value": round(np.random.lognormal(-2, 1), 4),
            "reference_doi": f"10.1234/paper_{idx % 15:04d}",  # 15 papers
            "split": split_label,
        })
    return records

train_data = generate_data(N_TRAIN, "train", 0)
test_data = generate_data(N_TEST, "test", N_TRAIN)

# --- Inject known leakage patterns ---

# L1: Exact duplicate — copy 3 train records into test
for i in range(3):
    dup = train_data[i].copy()
    dup["record_id"] = dup["record_id"].replace("R_train", "R_test_dup")
    dup["split"] = "test"
    test_data.append(dup)

# L2: Same enzyme, same substrate but different pH (near-duplicate entity)
# Already present because we have 20 enzyme families across 400 records

# L3: Sequence homology — add a test record with a very similar sequence
# (same enzyme family means same uniprot_id already present)

# L4: Same experimental campaign — same paper + same enzyme
# Already present: 15 papers × 20 enzymes

# L7: Same source — test records share DOIs with train
# Already present because reference_doi uses paper_{idx % 15}

df = pd.DataFrame(train_data + test_data)
df.to_csv("tests/fixtures/sample_enzyme_data.csv", index=False)
print(f"Generated {len(df)} records ({N_TRAIN} train, {N_TEST} test + {3} injected duplicates)")
print(f"Enzyme families: 20, Papers: 15, Substrates: 5")
print("\nKnown leakage patterns injected:")
print("  L1: 3 exact duplicates copied from train to test")
print("  L2: Same enzyme families appear in both train and test")
print("  L4: Same paper+enzyme combinations span train/test")
print("  L7: Same DOIs appear in both train and test")
print(f"\nSaved to: tests/fixtures/sample_enzyme_data.csv")
