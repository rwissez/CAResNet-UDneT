"""Extract dual-channel eight-revolution physics at frozen A-window centers."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "012"))
from physical import REVOLUTIONS, physical_features
from windgear.data.windowing import make_windows


def extract(source: Path, output: Path, per_file: int = 24) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "calib", "test", "test_ood"):
        scored = pd.read_csv(source / "A" / f"{split}.csv")
        rows = []
        for file, group in scored.groupby("file", sort=True):
            group = group.sort_values("sample_id").reset_index(drop=True)
            path = Path(group.iloc[0]["group"])
            mat = loadmat(path, variable_names=["Data", "SampleRate"])
            raw = np.asarray(mat["Data"], dtype=np.float32)
            fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
            speed = float(group.iloc[0].speed)
            if raw.ndim != 2 or raw.shape[1] < 2 or fs != 48000:
                raise ValueError(f"unexpected WT input: {path}")
            windows = make_windows(raw[:, 0][None, :], 4096, 2048, 300, "per_window_std")
            n_possible = (len(raw)-4096)//2048 + 1
            starts = np.unique(np.linspace(0,n_possible-1,300).round().astype(int)*2048)
            if len(windows) != len(group) or len(starts) != len(group):
                raise ValueError(f"A window mismatch: {file}")
            selected = np.unique(np.linspace(0,len(group)-1,per_file).round().astype(int))
            length = int(np.ceil(REVOLUTIONS*fs/speed))
            for i in selected:
                item=group.iloc[i]
                if hashlib.sha256(windows[i].tobytes()).hexdigest() != item.window_sha256:
                    raise ValueError(f"window hash mismatch: {item.sample_id}")
                center=int(starts[i]+2048)
                start=min(max(center-length//2,0),len(raw)-length)
                row={"sample_id":item.sample_id,"window_sha256":item.window_sha256,
                     "file":file,"class":item["class"],"split":split,"speed":speed,
                     "y_true":int(item.y_true),"window_start":int(starts[i]),
                     "context_start":start,"context_length":length}
                for channel in (0,1):
                    features=physical_features(raw[start:start+length,channel],speed,fs)
                    row.update({f"ch{channel}_{name}":value for name,value in features.items()})
                rows.append(row)
            print(json.dumps({"split":split,"file":file,"verified_windows":len(selected)}),flush=True)
        frame=pd.DataFrame(rows)
        frame.to_csv(output/f"{split}.csv",index=False)
    (output/"protocol.json").write_text(json.dumps({"source":str(source),"per_file":per_file,
        "A_length":4096,"A_channel":0,"physics_channels":[0,1],"physics_revolutions":8,
        "alignment":"same center, original A-window SHA-256 verified; physical context longer than A input",
        "physical_code":"012/physical.py"},indent=2),encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=ROOT/"015/b/outputs_40/pipeline")
    p.add_argument("--output",type=Path,default=ROOT/"016/outputs/features")
    p.add_argument("--per-file",type=int,default=24)
    a=p.parse_args()
    extract(a.source,a.output,a.per_file)
