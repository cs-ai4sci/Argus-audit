"""Independent original-annotation check and record witnesses for EC novelty."""
import hashlib
import json
import pandas as pd
from argus.tools.benchmark_reliability import ec_value


def generate(prepared,config,project_root):
    source=project_root/'data/raw/dlkcat/github/DLKcat/DeeplearningApproach/Data/database/Kcat_combination_0918_wildtype_mutant.json'
    original=json.loads(source.read_text()) if source.exists() else None
    result={'annotation_source_path':str(source),'annotation_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,
            'source_verified':original is not None,'source_scope':'Original published annotation, not independent functional ground truth','instances':{}}
    for protocol in config['protocols']:
        for seed in config['split_seeds']:
            frame=pd.read_csv(prepared/'splits'/f'{protocol}_{seed}.csv',usecols=['record_id','original_index','split','ec_number','substrate_name'],keep_default_na=False)
            if original is not None:
                expected=[str(original[int(i)].get('ECNumber','')).strip() for i in frame.original_index]
                if expected!=list(frame.ec_number):raise ValueError('EC annotation differs from original record ECNumber')
            train=frame.loc[frame.split.eq('train')];test=frame.loc[frame.split.eq('test')].copy()
            train_ec={v for v in train.ec_number.map(lambda x:ec_value(x,4)) if v is not None}
            test['complete_ec']=test.ec_number.map(lambda x:ec_value(x,4));known=test.loc[test.complete_ec.notna()];novel=known.loc[~known.complete_ec.isin(train_ec)]
            result['instances'][f'{protocol}_{seed}']={'train_complete_ec_unique_n':len(train_ec),'test_complete_ec_unique_n':int(known.complete_ec.nunique()),
                'valid_test_n':len(known),'missing_or_unresolved_test_n':len(test)-len(known),'unseen_test_n':len(novel),'unseen_unique_ec_n':int(novel.complete_ec.nunique()),
                'rate':len(novel)/len(known) if len(known) else None,'top_test_ec_counts':{str(k):int(v) for k,v in known.complete_ec.value_counts().head(8).items()},
                'witnesses':novel.head(5)[['record_id','original_index','ec_number','substrate_name']].to_dict('records')}
    return result
