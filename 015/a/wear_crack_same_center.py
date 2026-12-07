"""Wear/root-crack evidence audit on the exact A-stage window centers."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "012"))
from physical import REVOLUTIONS, physical_features
from windgear.data.windowing import make_windows

OUT = ROOT / "015/a/outputs_40/wear_crack_same_center"
A = ROOT / "015/b/outputs_40/pipeline/A"
SPLITS = ("train", "calib", "test", "test_ood")


def run(n_per_file=24):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        a = pd.read_csv(A / f"{split}.csv")
        for file, group in a[a["class"].isin(("wear", "root_crack"))].groupby("file", sort=True):
            group = group.sort_values("sample_id").reset_index(drop=True)
            path = Path(group.iloc[0]["group"])
            mat = loadmat(path, variable_names=["Data", "SampleRate"])
            raw = np.asarray(mat["Data"], dtype=np.float32)
            fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
            speed = float(group.iloc[0].speed)
            assert raw.ndim == 2 and raw.shape[1] >= 2 and fs == 48000
            windows = make_windows(raw[:, 0][None, :], 4096, 2048, 300, "per_window_std")
            assert len(windows) == len(group) == 300
            n_possible = (len(raw) - 4096) // 2048 + 1
            starts = np.unique(np.linspace(0, n_possible-1, 300).round().astype(int)*2048)
            assert len(starts) == len(group)
            chosen = np.unique(np.linspace(0, len(group)-1, n_per_file).round().astype(int))
            context_len = int(np.ceil(REVOLUTIONS*fs/speed))
            for i in chosen:
                record = group.iloc[i]
                assert hashlib.sha256(windows[i].tobytes()).hexdigest() == record.window_sha256
                center = int(starts[i]+2048)
                context_start = min(max(center-context_len//2, 0), len(raw)-context_len)
                row = {"split":split,"file":file,"class":record["class"],"speed":speed,
                       "sample_id":record.sample_id,"A_predicted_class":record.predicted_class,
                       "A_p_wear":record.p_wear,"A_p_root_crack":record.p_root_crack,
                       "A_correct_5class":int(record.predicted_class == record["class"]),
                       "window_start":int(starts[i]),"context_start":context_start,
                       "context_length":context_len}
                for ch in (0, 1):
                    feat = physical_features(raw[context_start:context_start+context_len, ch],speed,fs)
                    row.update({f"ch{ch}_{key}":val for key,val in feat.items()})
                rows.append(row)
            print(f"{split}: {file} {len(chosen)} verified windows",flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"features_and_predictions.csv",index=False)
    columns = list(frame.columns)
    groups = {"ch0": [c for c in columns if c.startswith("ch0_")],
              "ch1": [c for c in columns if c.startswith("ch1_")]}
    groups["both"] = groups["ch0"]+groups["ch1"]
    for ch in (0,1):
        groups[f"ch{ch}_severity"]=[f"ch{ch}_{k}" for k in ("rms","crest","kurtosis")]
        groups[f"ch{ch}_orders"]=[c for c in groups[f"ch{ch}"] if "fault_h" in c or "side_h" in c]
    groups["both_orders"]=groups["ch0_orders"]+groups["ch1_orders"]
    for ch in (0, 1):
        for band in (1,2,3):
            groups[f"ch{ch}_band{band}"] = [f"ch{ch}_{k}" for k in ("rms","crest","kurtosis")]+[c for c in groups[f"ch{ch}"] if c.startswith(f"ch{ch}_band{band}_")]
            groups[f"ch{ch}_band{band}_orders"]=[c for c in groups[f"ch{ch}_orders"] if c.startswith(f"ch{ch}_band{band}_")]
    score_rows=[]
    train=frame.split.eq("train")
    y=frame["class"].eq("wear").astype(int)
    for name,features in groups.items():
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000))
        model.fit(np.log1p(frame.loc[train,features].clip(lower=0)),y[train])
        frame[f"p_wear_{name}"]=model.predict_proba(np.log1p(frame[features].clip(lower=0)))[:,1]
    for split in SPLITS:
        for file, group in frame[frame.split.eq(split)].groupby("file",sort=True):
            yy=group["class"].eq("wear").astype(int)
            scores={"split":split,"file":file,"class":group.iloc[0]["class"],"speed":group.iloc[0].speed,
                    "n":len(group),"A_5class_correct":group.A_correct_5class.sum(),
                    "A_to_root_crack":group.A_predicted_class.eq("root_crack").sum(),
                    "A_binary_correct":((group.A_p_wear > group.A_p_root_crack).astype(int)==yy).sum()}
            for name in groups:
                scores[f"{name}_binary_correct"]=((frame.loc[group.index,f"p_wear_{name}"]>=0.5).astype(int)==yy).sum()
            score_rows.append(scores)
    frame.to_csv(OUT/"features_and_predictions.csv",index=False)
    pd.DataFrame(score_rows).to_csv(OUT/"per_file.csv",index=False)
    metrics=[]
    for split in SPLITS:
        g=frame[frame.split.eq(split)]
        yy=g["class"].eq("wear").astype(int)
        for name,score in [("A_binary",g.A_p_wear/(g.A_p_wear+g.A_p_root_crack+1e-12))]+[(name,g[f"p_wear_{name}"]) for name in groups]:
            correct=((score>=0.5).astype(int)==yy)
            metrics.append({"split":split,"representation":name,"n":len(g),"accuracy":correct.mean(),
                            "wear_recall":correct[yy.eq(1)].mean(),"crack_recall":correct[yy.eq(0)].mean(),
                            "binary_auc":roc_auc_score(yy,score)})
    pd.DataFrame(metrics).to_csv(OUT/"summary.csv",index=False)
    (OUT/"protocol.json").write_text(json.dumps({"A_stage":"015/b/outputs_40/pipeline/A",
        "windows_per_file":n_per_file,"A_window_length":4096,"A_channel":0,
        "physical_channels":[0,1],"physical_context_revolutions":8,
        "alignment":"exact A-stage SHA-256 windows; physical context centered on same window",
        "classifier":"binary log1p features + StandardScaler + LogisticRegression(C=1); fit on train only",
        "caution":"same center but physics receives longer context; binary wear/crack not five-class"},indent=2),encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
