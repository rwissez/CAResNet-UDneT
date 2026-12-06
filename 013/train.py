"""Five-class eight-revolution physics model, with matched no-prior control."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"012"))
from loss import missing_tooth_prior_loss

CLASSES=("healthy","broken","missing_tooth","root_crack","wear")


class PhysicalClassifier(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features,32),nn.GELU(),nn.Linear(32,16),nn.GELU(),nn.Linear(16,5))

    def forward(self,x):
        return self.net(x)


def load_windows(path):
    frame=pd.read_csv(path)
    keys=["split","file","class","condition","speed","excerpt"]
    features=[c for c in frame if c.startswith("band") or c in ("crest","kurtosis")]
    a=frame[frame.channel.eq(0)].set_index(keys).sort_index()
    b=frame[frame.channel.eq(1)].set_index(keys).sort_index()
    if not a.index.equals(b.index): raise ValueError("channel windows differ")
    combined=a[features].add_prefix("ch0_").join(b[features].add_prefix("ch1_"))
    combined=combined.reset_index()
    if combined.duplicated(keys).any(): raise ValueError("duplicate physical windows")
    return combined,[f"ch0_{c}" for c in features]+[f"ch1_{c}" for c in features]


def run(audit,output,epochs,seed):
    audit,output=Path(audit),Path(output)
    if output.exists() and any(output.iterdir()): raise ValueError("Use a fresh output directory")
    output.mkdir(parents=True)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    frame,features=load_windows(audit/"windows.csv")
    files=pd.read_csv(audit/"files.csv")
    train_files=files[(files.split=="train")&(files.channel==1)]
    yes=train_files[train_files["class"]=="missing_tooth"].band2_fault_h1
    no=train_files[train_files["class"]!="missing_tooth"].band2_fault_h1
    if yes.min()<=no.max(): raise ValueError("no train-only physical gap")
    boundary=float((yes.min()+no.max())/2)
    train=frame[frame.split=="train"]
    mean=train[features].mean().to_numpy(dtype=np.float32)
    std=np.maximum(train[features].std().to_numpy(dtype=np.float32),1e-4)
    arrays={}
    for split,part in frame.groupby("split",sort=False):
        x=np.clip((part[features].to_numpy(dtype=np.float32)-mean)/std,-10,10)
        y=part["class"].map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        arrays[split]=(torch.from_numpy(x),torch.from_numpy(y),torch.tensor(part.ch1_band2_fault_h1.to_numpy(),dtype=torch.float32),part.reset_index(drop=True))
    def evaluate(model,split):
        model.eval()
        x,y,physical,meta=arrays[split]
        with torch.no_grad(): z=model(x).numpy()
        p=z.argmax(1)
        return float(f1_score(y,p,labels=range(5),average="macro",zero_division=0)),z
    results=[]
    for name,weight in (("control",0.),("physical",.1)):
        torch.manual_seed(seed)
        model=PhysicalClassifier(len(features))
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        best=(-1.,0)
        history=[]
        for epoch in range(1,epochs+1):
            model.train()
            x,y,physical,_=arrays["train"]
            losses=[]
            for ids in torch.randperm(len(x)).split(40):
                z=model(x[ids])
                loss=F.cross_entropy(z,y[ids])
                if weight:
                    loss=loss+missing_tooth_prior_loss(z,physical[ids],boundary,strength=weight)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            val,_=evaluate(model,"calib")
            history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"calib_macro_f1":val})
            print(json.dumps({"model":name,**history[-1]}),flush=True)
            if val>best[0]+1e-8:
                best=(val,epoch)
                torch.save({"state_dict":copy.deepcopy(model.state_dict()),"features":features,
                            "mean":mean,"std":std,"boundary":boundary,"prior_weight":weight,
                            "epoch":epoch,"calib_macro_f1":val},output/f"{name}_best.pt")
        pd.DataFrame(history).to_csv(output/f"{name}_history.csv",index=False)
        model.load_state_dict(torch.load(output/f"{name}_best.pt",weights_only=False)["state_dict"])
        for split in ("train","calib","test","test_ood"):
            macro,logits=evaluate(model,split)
            x,y,physical,meta=arrays[split]
            pred=logits.argmax(1)
            out=meta[["file","class","condition","speed","excerpt"]].copy()
            out["y_true"]=y.numpy()
            out["pred"]=pred
            out["physical_response"]=physical.numpy()
            out["physical_score"]=physical.numpy()-boundary
            for i,c in enumerate(CLASSES): out[f"logit_{c}"]=logits[:,i]
            out.to_csv(output/f"{name}_{split}.csv",index=False)
            cm=confusion_matrix(y,pred,labels=range(5))
            file_rows=[]
            for file,group in out.groupby("file"):
                vote=int(group.pred.value_counts().idxmax())
                file_rows.append({"file":file,"true":int(group.y_true.iloc[0]),"pred":vote,"correct":vote==int(group.y_true.iloc[0])})
            results.append({"model":name,"split":split,"accuracy":float(accuracy_score(y,pred)),
                            "macro_f1":macro,"file_correct":sum(row["correct"] for row in file_rows),
                            "file_total":len(file_rows),"missing_recall":float(cm[2,2]/max(cm[2].sum(),1)),
                            "wear_recall":float(cm[4,4]/max(cm[4].sum(),1)),"confusion":json.dumps(cm.tolist())})
    pd.DataFrame(results).to_csv(output/"comparison.csv",index=False)
    (output/"protocol.json").write_text(json.dumps({"window":"eight nominal revolutions", "training_files":sorted(train.file.unique()),
       "boundary":boundary,"boundary_source":"train files only","physical_weight":.1,
       "calib_used_for":"epoch selection only","test_used_for_training_or_selection":False,"seed":seed},indent=2),encoding="utf-8")
    print(pd.DataFrame(results).drop(columns="confusion").to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit",default=str(ROOT/"012"/"outputs"/"audit"))
    p.add_argument("--output",default=str(ROOT/"013"/"outputs"/"physical_training"))
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    run(a.audit,a.output,a.epochs,a.seed)
