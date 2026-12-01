"""Deterministic, policy-scoped benchmark diagnostics linked to Argus evidence.

These measurements describe exposure/distribution, not automatic leakage labels.
"""
from collections import defaultdict
from functools import lru_cache
import hashlib
import re

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from argus.core.policy_verification import verify_policy, normalize_policy_value
from argus.models.policy import AuditPolicy

METHOD_VERSION='argus-benchmark-reliability-v1'
RULE_COLUMNS={'exact_pair':['normalized_sequence','canonical_smiles'],
              'exact_sequence':['normalized_sequence'],'substrate':['canonical_smiles']}


@lru_cache(maxsize=None)
def canonical_smiles(value):
    from rdkit import Chem
    molecule=Chem.MolFromSmiles(value)
    if molecule is None or molecule.GetNumAtoms()==0:
        raise ValueError('Invalid or empty SMILES; no silent record exclusion')
    return Chem.MolToSmiles(molecule,canonical=True,isomericSmiles=True)


def validate_identity_fields(frame):
    if frame.empty:raise ValueError('Empty dataset')
    if frame.record_id.eq('').any() or frame.record_id.duplicated().any():raise ValueError('Missing or duplicate record_id')
    normalized=frame.sequence.map(lambda x:normalize_policy_value(x,'protein_sequence'))
    if normalized.eq('').any():raise ValueError('Missing sequence')
    canonical=frame.substrate_smiles.map(canonical_smiles)
    if not normalized.equals(frame.normalized_sequence):raise ValueError('Normalized sequence does not match original inputs')
    if not canonical.equals(frame.canonical_smiles):raise ValueError('Canonical SMILES does not match original inputs')
    return {'records':len(frame),'invalid_smiles_count':0,'empty_sequences':0,
            'molecular_normalization':'RDKit canonical isomeric SMILES; no salt/tautomer/protonation merging',
            'sequence_normalization':'whitespace removed, uppercase; exact complete sequence'}


def target_shift(train, evaluation):
    a=np.asarray(train,dtype=float);b=np.asarray(evaluation,dtype=float)
    if not len(a) or not len(b):raise ValueError('Empty target boundary')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite target')
    return {'target_ks_statistic':float(ks_2samp(a,b).statistic),
            'target_wasserstein_distance':float(wasserstein_distance(a,b)),
            'target_mean_difference':float(b.mean()-a.mean()),
            'target_std_difference':float(b.std()-a.std()),
            'train_target_mean':float(a.mean()),'test_target_mean':float(b.mean()),
            'train_target_std':float(a.std()),'test_target_std':float(b.std()),
            'target_std_ddof':0,'mean_difference_direction':'evaluation minus exposure'}


def ec_value(value,level):
    value=str(value).strip()
    if value.lower() in {'','nan','none','null','unknown'}:return None
    parts=value.split('.')
    if len(parts)!=4 or not re.fullmatch('[1-7]',parts[0]):return None
    if any(not re.fullmatch(r'\d+|-',part) for part in parts[1:]):return None
    if any(part=='-' for part in parts[:level]):return None
    return '.'.join(parts[:level])


def ec_shift(train,evaluation):
    result={};coverage={}
    for level in [1,2,4]:
        aa=[ec_value(v,level) for v in train];bb=[ec_value(v,level) for v in evaluation]
        a=[v for v in aa if v is not None];b=[v for v in bb if v is not None]
        key=f'level{level}';coverage[key]={'train_valid_n':len(a),'test_valid_n':len(b),
            'train_missing_or_unresolved_rate':1-len(a)/len(aa) if aa else None,
            'test_missing_or_unresolved_rate':1-len(b)/len(bb) if bb else None}
        if not a or not b:
            jsd=None;unseen=None
        else:
            cats=sorted(set(a)|set(b));ac=pd.Series(a).value_counts();bc=pd.Series(b).value_counts()
            pa=np.array([ac.get(k,0) for k in cats],float);pb=np.array([bc.get(k,0) for k in cats],float)
            jsd=float(jensenshannon(pa/pa.sum(),pb/pb.sum(),base=2)**2)
            unseen=float(np.mean([v not in set(a) for v in b]))
        result[f'ec_level{level}_jsd']=jsd
        result[f'unseen_ec_level{level}_rate']=unseen
    result['unseen_ec_rate']=result['unseen_ec_level4_rate']
    return result,{'coverage':coverage,'jsd_definition':'Jensen-Shannon divergence base2, squared scipy distance; [0,1]',
                   'missing_handling':'Conditional on resolved EC at each level; missing/unresolved not a category or novel EC',
                   'unseen_ec_rate_denominator':'evaluation records with resolved complete four-level EC'}


def audit_boundary(csv_path,frame,exposure='train',evaluation='test'):
    """Full Argus relation verification plus per-evaluation-record evidence."""
    if frame.empty:raise ValueError('Empty dataset')
    if frame.record_id.duplicated().any():raise ValueError('Duplicate record_id')
    left=frame.loc[frame.split.eq(exposure)];right=frame.loc[frame.split.eq(evaluation)]
    if left.empty or right.empty:raise ValueError('Empty exposure or evaluation boundary')
    source_hash=hashlib.sha256(csv_path.read_bytes()).hexdigest();results={};annotations={rid:{'record_id':rid,'exposure':exposure,'evaluation':evaluation,'source_sha256':source_hash,'rules':{}} for rid in right.record_id}
    for name,columns in RULE_COLUMNS.items():
        policy=AuditPolicy(policy_id=f'{METHOD_VERSION}:{exposure}--{evaluation}:{name}',
            generalization_target='Diagnostic exact identity exposure; prohibited only when the caller target requires this exclusivity',
            policy_source='author_defined_double_entity_target; no inferred publication promise',criterion='exact_key_exclusivity',
            columns=columns,train_values=[exposure],test_values=[evaluation],ignored_split_values=[s for s in ['train','val','test'] if s not in [exposure,evaluation]],normalization='none')
        verified=verify_policy(csv_path,policy)
        if not verified['verification_complete']:raise ValueError(f'Incomplete Argus verification: {verified["reason"]}')
        groups=defaultdict(list)
        for row in left[['record_id',*columns]].itertuples(index=False,name=None):groups[tuple(row[1:])].append(row[0])
        affected=0;pairs=0
        evidence_id=f'{source_hash[:16]}:{exposure}--{evaluation}:{name}'
        for row in right[['record_id',*columns]].itertuples(index=False,name=None):
            related=groups.get(tuple(row[1:]),[]);affected+=bool(related);pairs+=len(related)
            annotations[row[0]]['rules'][name]={'present':bool(related),'related_training_record_count':len(related),
                'example_training_record_ids':related[:5],'examples_complete':len(related)<=5,'evidence_id':evidence_id,'policy_id':policy.policy_id}
        assert verified['source_dataset_sha256']==source_hash and affected==verified['affected_test_count'] and pairs==verified['pair_count']
        verified['evidence_id']=evidence_id
        results[name]={'affected_count':affected,'affected_rate':affected/len(right),'cross_record_pair_count':pairs,'verification':verified}
    return results,list(annotations.values())
