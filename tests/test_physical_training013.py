import sys
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import torch

path=Path(__file__).resolve().parents[1]/"013"/"train.py"
spec=importlib.util.spec_from_file_location("physical_training_013",path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
PhysicalClassifier,load_windows=module.PhysicalClassifier,module.load_windows


def test_physical_classifier_learns_five_class_gradient():
    model=PhysicalClassifier(12)
    logits=model(torch.randn(5,12))
    assert logits.shape==(5,5)
    torch.nn.functional.cross_entropy(logits,torch.arange(5)).backward()
    assert model.net[-1].weight.grad.abs().sum()>0


def test_channel_alignment_rejects_missing_channel(tmp_path):
    frame=pd.DataFrame({"split":["train"],"file":["x"],"class":["healthy"],
                        "condition":[1],"speed":[20],"excerpt":[0],"channel":[0],
                        "band1_fault_h1":[1.]})
    path=tmp_path/"windows.csv"
    frame.to_csv(path,index=False)
    with pytest.raises(ValueError):
        load_windows(path)
