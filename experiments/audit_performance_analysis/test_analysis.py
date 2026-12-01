"""Required edge-case tests for deterministic audit/performance integration."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import pandas as pd
from argus.tools.benchmark_reliability import audit_boundary,canonical_smiles,ec_shift,target_shift,validate_identity_fields
from run_analysis import validate_completed,correlation,sha,calc


def frame(test_sequences=('AAA','CCC'),test_smiles=('CC','O')):
    seq=['AAA','BBB',*test_sequences];smiles=['CC','N',*test_smiles]
    return pd.DataFrame({'record_id':[f'r{i}' for i in range(len(seq))],'split':['train','train',*['test']*len(test_sequences)],'sequence':seq,'normalized_sequence':seq,'substrate_smiles':smiles,'canonical_smiles':[canonical_smiles(s) for s in smiles],'log10_label_value':[0.,.5,*list(range(1,len(test_sequences)+1))]})


class AuditAnalysisTests(unittest.TestCase):
    def test_ec_annotation_provenance_and_mismatch(self):
        from ec_evidence import generate
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'data/raw/dlkcat/github/DLKcat/DeeplearningApproach/Data/database/Kcat_combination_0918_wildtype_mutant.json';source.parent.mkdir(parents=True)
            source.write_text(json.dumps([{'ECNumber':'1.1.1.1'},{'ECNumber':'2.1.1.1'}]))
            prepared=root/'prepared';(prepared/'splits').mkdir(parents=True)
            data=pd.DataFrame({'record_id':['a','b'],'original_index':[0,1],'split':['train','test'],'ec_number':['1.1.1.1','2.1.1.1'],'substrate_name':['A','B']})
            path=prepared/'splits/random_11.csv';data.to_csv(path,index=False)
            value=generate(prepared,{'protocols':['random'],'split_seeds':[11]},root)
            self.assertTrue(value['source_verified']);self.assertEqual(value['instances']['random_11']['unseen_test_n'],1)
            data.loc[1,'ec_number']='3.1.1.1';data.to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'EC annotation differs'):generate(prepared,{'protocols':['random'],'split_seeds':[11]},root)

    def audit(self,data):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'data.csv';data.to_csv(path,index=False);return audit_boundary(path,data)

    def test_no_overlap(self):
        result,_=self.audit(frame(('CCC','DDD'),('O','S')))
        self.assertEqual(result['exact_pair']['affected_rate'],0);self.assertEqual(result['exact_sequence']['affected_rate'],0)

    def test_complete_overlap(self):
        result,_=self.audit(frame(('AAA','BBB'),('CC','N')))
        self.assertEqual(result['exact_pair']['affected_rate'],1);self.assertEqual(result['substrate']['affected_count'],2)

    def test_partial_overlap(self):
        result,annotations=self.audit(frame())
        self.assertEqual(result['exact_pair']['affected_rate'],.5)
        self.assertEqual(annotations[0]['rules']['exact_pair']['example_training_record_ids'],['r0'])

    def test_duplicate_test_inputs_keep_record_denominator(self):
        result,_=self.audit(frame(('AAA','AAA','CCC'),('CC','CC','O')))
        self.assertEqual(result['exact_pair']['affected_count'],2)
        self.assertAlmostEqual(result['exact_pair']['affected_rate'],2/3)

    def test_duplicate_record_ids_rejected(self):
        d=frame();d.loc[3,'record_id']='r2'
        with self.assertRaisesRegex(ValueError,'duplicate'):validate_identity_fields(d)

    def test_empty_dataset(self):
        with self.assertRaisesRegex(ValueError,'Empty'):validate_identity_fields(frame().iloc[:0])
        with self.assertRaisesRegex(ValueError,'Empty'):target_shift([],[])

    def test_missing_ec(self):
        result,info=ec_shift(['','unknown'],['',''])
        self.assertIsNone(result['ec_level1_jsd']);self.assertIsNone(result['unseen_ec_rate'])
        self.assertEqual(info['coverage']['level1']['test_missing_or_unresolved_rate'],1)

    def test_partial_ec_and_jsd_definition(self):
        result,info=ec_shift(['1.1.-.-','1.1.1.1'],['2.1.1.1',''])
        self.assertAlmostEqual(result['ec_level1_jsd'],1)
        self.assertEqual(result['unseen_ec_rate'],1)
        self.assertEqual(info['coverage']['level4']['train_valid_n'],1)
        self.assertEqual(info['coverage']['level1']['test_missing_or_unresolved_rate'],.5)

    def test_invalid_smiles_not_silently_dropped(self):
        d=frame();d.loc[0,'substrate_smiles']='this_is_not_a_molecule'
        with self.assertRaisesRegex(ValueError,'Invalid'):validate_identity_fields(d)

    def test_repeated_sequence_with_different_substrate(self):
        result,_=self.audit(frame(('AAA','AAA'),('O','S')))
        self.assertEqual(result['exact_sequence']['affected_rate'],1);self.assertEqual(result['exact_pair']['affected_rate'],0)

    def test_equivalent_smiles_and_sequence_normalization(self):
        self.assertEqual(canonical_smiles('OCC'),canonical_smiles('CCO'))
        d=frame();d.loc[0,'sequence']=' a a a ';validate_identity_fields(d)

    def test_missing_metric_and_input_mismatch(self):
        data=frame();test=data.loc[data.split.eq('test')]
        pred=pd.DataFrame({'record_id':test.record_id,'y_true_log10':test.log10_label_value,'y_pred_log10':[1.1,1.9],'protocol':'random','split_seed':11,'training_seed':101})
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'data.csv';data.to_csv(path,index=False)
            result={'status':'completed','scope':'full_records_training_run','protocol':'random','split_seed':11,'training_seed':101,'split_sha256':sha(path),'test_metrics_log10':calc(pred.y_true_log10.to_numpy(),pred.y_pred_log10.to_numpy())}
            validate_completed(result,pred,data,path,'random',11,101)
            result['test_metrics_log10'].pop('mae')
            with self.assertRaisesRegex(ValueError,'Missing performance'):validate_completed(result,pred,data,path,'random',11,101)
            result['split_sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'hash mismatch'):validate_completed(result,pred,data,path,'random',11,101)

    def test_missing_and_constant_correlations(self):
        self.assertEqual(correlation([None,None],[1,2])['n'],0)
        self.assertIsNone(correlation([1,1,1],[1,2,3])['spearman_rho'])


if __name__=='__main__':unittest.main()
