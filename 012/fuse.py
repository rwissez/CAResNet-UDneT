"""Record-level physical evidence gate over frozen five-class logits."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, accuracy_score
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/"007"))
sys.path.insert(0,str(ROOT))
from windgear.uncertainty.evaluator import fit_calibration, evaluate_split
import torch

CLASSES=("healthy","broken","missing_tooth","root_crack","wear")
WEIGHTS=(0.,.25,.5,1.,2.,4.,8.)


def fuse(frame: pd.DataFrame, evidence: pd.DataFrame, threshold: float, scale: float, weight: float):
    if frame.file.isna().any() or frame.sample_id.duplicated().any():
        raise ValueError("invalid prediction IDs")
    if evidence.file.duplicated().any():
        raise ValueError("one physical row per file required")
    joined=frame.merge(evidence[["file","band2_fault_h1"]],on="file",how="left",validate="many_to_one")
    if joined.band2_fault_h1.isna().any() or len(joined)!=len(frame):
        raise ValueError("physical evidence missing")
    logits=joined[[f"logit_{c}" for c in CLASSES]].to_numpy().copy()
    physical_score=np.clip((joined.band2_fault_h1.to_numpy()-threshold)/scale,-4,4)
    logits[:,2]+=weight*physical_score
    probs=softmax(logits,axis=1)
    joined["physical_missing_score"]=physical_score
    joined["physical_weight"]=weight
    joined["physical_gate"]=1/(1+np.exp(-physical_score))
    joined["pred_before"]=joined.pred
    joined["pred"]=probs.argmax(1)
    joined["predicted_class"]=[CLASSES[i] for i in joined.pred]
    joined["confidence"]=probs.max(1)
    joined["entropy"]=-(probs*np.log(np.maximum(probs,1e-12))).sum(1)
    for i,c in enumerate(CLASSES):
        joined[f"p_{c}"]=probs[:,i]
        joined[f"logit_{c}"]=logits[:,i]
    return joined


def score(frame):
    return float(f1_score(frame.y_true,frame.pred,labels=range(5),average="macro",zero_division=0))


def run(source, audit, output):
    source,audit,output=Path(source),Path(audit),Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    output.mkdir(parents=True)
    files=pd.read_csv(audit/"files.csv")
    evidence=files[files.channel==1]
    tr=evidence[evidence.split=="train"]
    yes=tr[tr["class"]=="missing_tooth"].band2_fault_h1
    no=tr[tr["class"]!="missing_tooth"].band2_fault_h1
    if yes.min()<=no.max():
        raise ValueError("train physical boundary does not separate missing tooth")
    threshold=float((yes.min()+no.max())/2)
    scale=float((yes.min()-no.max())/2)
    calibration=pd.read_csv(source/"A"/"calib.csv")
    selection=[]
    for weight in WEIGHTS:
        result=fuse(calibration,evidence,threshold,scale,weight)
        selection.append({"weight":weight,"calib_macro_f1":score(result),
                          "calib_accuracy":float(accuracy_score(result.y_true,result.pred))})
    choice=max(selection,key=lambda x:(x["calib_macro_f1"],-x["weight"]))
    pd.DataFrame(selection).to_csv(output/"calib_selection.csv",index=False)
    cfg=torch.load(source/"final_model.pt",map_location="cpu",weights_only=False)["cfg"]
    calib_fused=fuse(calibration,evidence,threshold,scale,choice["weight"])
    logit_cols=[f"logit_{c}" for c in CLASSES]
    context=fit_calibration(calib_fused[logit_cols].to_numpy(),calib_fused.y_true.to_numpy(),cfg)
    (output/"calibration.json").write_text(json.dumps({"temperature":float(context["temperature"])}),encoding="utf-8")
    rows=[]
    for split in ("train","calib","test","test_ood"):
        base=pd.read_csv(source/"A"/f"{split}.csv")
        frame=fuse(base,evidence,threshold,scale,choice["weight"])
        frame.to_csv(output/f"{split}.csv",index=False)
        old=base.pred.eq(base.y_true).to_numpy()
        new=frame.pred.eq(frame.y_true).to_numpy()
        reliability=evaluate_split(frame[logit_cols].to_numpy(),frame.y_true.to_numpy(),cfg,context)
        for c in ("all",)+CLASSES:
            mask=np.ones(len(base),dtype=bool) if c=="all" else base.true_class.eq(c).to_numpy()
            rows.append({"split":split,"class":c,"n":int(mask.sum()),
                         "accuracy":float(new[mask].mean()),
                         "ece":float(reliability["V2"]["ece"]) if c=="all" else np.nan,
                         "aurc":float(reliability["V2"]["aurc"]) if c=="all" else np.nan,
                         "wrong_to_right":int((~old&new&mask).sum()),
                         "right_to_wrong":int((old&~new&mask).sum())})
    pd.DataFrame(rows).to_csv(output/"comparison.csv",index=False)
    (output/"selection.json").write_text(json.dumps({"threshold":threshold,"scale":scale,"selected":choice,
       "weights":WEIGHTS,"threshold_source":"training original files, ch1 band2 3.125-order median",
       "weight_source":"calib macro-F1 only","test_used_for_selection":False,
       "scope":"record-level physical evidence; not a per-window learned uncertainty gate"},indent=2),encoding="utf-8")
    print(pd.DataFrame(rows).query("`class` in ['all','missing_tooth','wear']").to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(ROOT/"007"/"outputs"/"pipeline_007"))
    p.add_argument("--audit",default=str(ROOT/"012"/"outputs"/"audit"))
    p.add_argument("--output",default=str(ROOT/"012"/"outputs"/"physical_gate"))
    a=p.parse_args()
    run(a.source,a.audit,a.output)
