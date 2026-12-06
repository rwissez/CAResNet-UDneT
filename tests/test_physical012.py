import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"012"))
from physical import physical_features


def test_fault_order_response_and_window_requirement():
    fs,speed=48000,20
    n=20000
    t=np.arange(n)/fs
    carrier=np.cos(2*np.pi*2000*t)
    modulated=(1+.8*np.cos(2*np.pi*3.125*speed*t))*carrier
    flat=carrier.copy()
    damaged=physical_features(modulated,speed)
    healthy=physical_features(flat,speed)
    assert damaged["band2_fault_h1"]>healthy["band2_fault_h1"]
    with pytest.raises(ValueError):
        physical_features(modulated[:4096],speed)
