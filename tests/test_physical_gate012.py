import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"012"))
from fuse import fuse


def test_physical_gate_changes_only_missing_logit_and_preserves_ids():
    base=pd.DataFrame({"sample_id":["a","b"],"file":["f1","f2"],"y_true":[2,4],"pred":[4,4],
                       **{f"logit_{c}":[0.,0.] for c in ("healthy","broken","missing_tooth","root_crack","wear")}})
    evidence=pd.DataFrame({"file":["f1","f2"],"band2_fault_h1":[4.,1.]})
    result=fuse(base,evidence,2.5,1.,2.)
    assert result.sample_id.tolist()==["a","b"]
    assert result.loc[0,"logit_missing_tooth"]>0
    assert result.loc[1,"logit_missing_tooth"]<0
    assert (result.logit_wear==0).all()
