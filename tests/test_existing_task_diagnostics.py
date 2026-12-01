import pandas as pd
import pytest
from scripts.prepare_existing_task_diagnostics import derive_boundary


def test_public_membership_maps_preserve_row_order():
    frame=pd.DataFrame({'release_file':['heldout.csv','fit.csv'],'Sequence':['AAA','BBB']})
    source=frame.copy()
    labels=derive_boundary(frame,{'membership':{'audit_side_by_release_file':{'fit.csv':'train','heldout.csv':'test'}}})
    assert labels.tolist()==['test','train'] and frame.equals(source)
    fold=pd.DataFrame({'fold':['9.0','0.0']})
    assert derive_boundary(fold,{'membership':{'audit_side_by_fold':{'9.0':'test','0.0':'train'}}}).tolist()==['test','train']


def test_absent_or_ambiguous_boundaries_are_not_invented():
    with pytest.raises(ValueError,match='No explicit public membership'):
        derive_boundary(pd.DataFrame({'x':[1,2]}),{'membership':{}})
    with pytest.raises(ValueError,match='does not resolve'):
        derive_boundary(pd.DataFrame({'release_file':['a','missing']}),
            {'membership':{'audit_side_by_release_file':{'a':'train'}}})
