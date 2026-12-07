"""Train feature-level three-band correction and then uncertainty-conditioned gate."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model import PhysicsCorrection
from windgear.models import build_model

CLASSES=("healthy","broken","missing_tooth","root_crack","wear")
SPLITS=("train","calib","test","test_ood")


def load(source:Path, features:Path):
    physical={s:pd.read_csv(features/f"{s}.csv") for s in SPLITS}
    cols=[c for c in physical["train"].columns if c.startswith(("ch0_","ch1_"))]
    # Each band includes envelope RMS, four fault harmonics and four carrier sidebands.
    assert len(cols)==60 and all(set(cols).issubset(d.columns) for d in physical.values())
    sets={}
    for split in SPLITS:
        cache=torch.load(source/"feature_cache"/f"{split}.pt",map_location="cpu",weights_only=False)
        meta=cache["meta"]
        frame=physical[split].set_index("sample_id")
        if frame.index.has_duplicates or not set(frame.index).issubset(set(meta.sample_id)):
            raise ValueError(f"feature IDs invalid: {split}")
        ids=meta.set_index("sample_id").index.get_indexer(frame.index)
        matched=meta.iloc[ids].reset_index(drop=True)
        aligned=frame.reset_index()
        if not (matched.window_sha256.to_numpy()==aligned.window_sha256.to_numpy()).all():
            raise ValueError(f"feature hash mismatch: {split}")
        y=cache["labels"][ids]
        if not np.array_equal(y.numpy(),aligned.y_true.to_numpy()):
            raise ValueError(f"label mismatch: {split}")
        sets[split]={"feature":cache["features"][ids].float(),"physical":torch.tensor(aligned[cols].to_numpy(),dtype=torch.float32),
                     "label":y.long(),"meta":aligned}
    return sets,cols


@torch.no_grad()
def evaluate(model,head,part,device,mode):
    model.eval();head.eval()
    outputs={k:[] for k in ("logits","base_logits","physical_logits","gate","delta_ratio")}
    for ix in torch.arange(len(part["label"])).split(64):
        out=model(part["feature"][ix].to(device),part["physical"][ix].to(device),head,mode)
        for k in outputs: outputs[k].append(out[k].cpu())
    return {k:torch.cat(v) for k,v in outputs.items()}


def score(pred,part):
    return float(f1_score(part["label"].numpy(),pred["logits"].argmax(1).numpy(),labels=range(5),average="macro",zero_division=0))


def train_phase(model,head,sets,device,output,phase,epochs,lr):
    mode="ungated" if phase=="P" else "gated"
    for p in model.parameters():p.requires_grad_(phase=="P")
    if phase=="G":
        for p in model.gate.parameters():p.requires_grad_(True)
    for p in head.parameters():p.requires_grad_(False)
    params=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)
    output.mkdir(parents=True,exist_ok=True)
    best=-1.;best_epoch=0;rows=[]
    for epoch in range(1,epochs+1):
        model.train();losses=[]
        for ix in torch.randperm(len(sets["train"]["label"])).split(32):
            part=sets["train"]
            feature=part["feature"][ix].to(device)
            physical=part["physical"][ix].to(device)
            y=part["label"][ix].to(device)
            out=model(feature,physical,head,mode)
            ce=F.cross_entropy(out["logits"],y)
            aux=F.cross_entropy(out["physical_logits"],y)
            base_ce=F.cross_entropy(out["base_logits"].detach(),y,reduction="none")
            new_ce=F.cross_entropy(out["logits"],y,reduction="none")
            protected=out["base_logits"].argmax(1).eq(y)
            harm=(F.relu(new_ce-base_ce)*protected).mean()
            loss=ce+(0.5*aux if phase=="P" else 0)+0.5*harm+0.02*out["delta_ratio"].square().mean()
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.)
            optim.step();losses.append(float(loss.detach()))
        val=evaluate(model,head,sets["calib"],device,mode)
        f1=score(val,sets["calib"])
        row={"phase":phase,"epoch":epoch,"train_loss":float(np.mean(losses)),"calib_macro_f1":f1,
             "calib_gate_mean":float(val["gate"].mean())}
        rows.append(row);print(json.dumps(row),flush=True)
        pd.DataFrame(rows).to_csv(output/"history.csv",index=False)
        if f1>best+1e-8:
            best=f1;best_epoch=epoch
            torch.save({"state_dict":model.state_dict(),"epoch":epoch,"calib_macro_f1":f1},output/"best.pt")
    model.load_state_dict(torch.load(output/"best.pt",map_location=device,weights_only=False)["state_dict"])
    (output/"selection.json").write_text(json.dumps({"best_epoch":best_epoch,"calib_macro_f1":best}),encoding="utf-8")
    return model


def report(stage,model,head,sets,device,output):
    mode="ungated" if stage=="P" else "gated"
    rows=[]
    for split in ("calib","test","test_ood"):
        part=sets[split];out=evaluate(model,head,part,device,mode)
        y=part["label"].numpy();pred=out["logits"].argmax(1).numpy();base=out["base_logits"].argmax(1).numpy()
        physical=out["physical_logits"].argmax(1).numpy()
        probs=out["logits"].softmax(1).numpy()
        frame=part["meta"][["sample_id","file","class","speed","y_true"]].copy()
        frame["pred_base"]=base;frame["pred_physical_aux"]=physical;frame["pred"]=pred
        frame["confidence"]=probs.max(1);frame["entropy"]=-(probs*np.log(np.maximum(probs,1e-12))).sum(1)
        frame["gate"]=out["gate"].numpy();frame["delta_ratio"]=out["delta_ratio"].numpy()
        for i,name in enumerate(CLASSES):frame[f"p_{name}"]=probs[:,i]
        frame.to_csv(output/f"{stage}_{split}.csv",index=False)
        cm=confusion_matrix(y,pred,labels=range(5))
        rows.append({"stage":stage,"split":split,"n_windows":len(y),"n_files":frame.file.nunique(),
                     "accuracy":float(np.mean(pred==y)),"macro_f1":float(f1_score(y,pred,labels=range(5),average="macro",zero_division=0)),
                     "base_accuracy":float(np.mean(base==y)),"physical_aux_accuracy":float(np.mean(physical==y)),
                     "wear_recall":float(cm[4,4]/max(1,cm[4].sum())),
                     "crack_recall":float(cm[3,3]/max(1,cm[3].sum())),
                     "wrong_to_right":int(np.sum((base!=y)&(pred==y))),
                     "right_to_wrong":int(np.sum((base==y)&(pred!=y))),
                     "gate_std":float(out["gate"].std()),"confusion":json.dumps(cm.tolist())})
    return rows


def run(args):
    torch.set_num_threads(2);torch.manual_seed(0);np.random.seed(0)
    source=args.source.resolve();features=args.features.resolve();output=args.output.resolve()
    if output.exists() and any(output.iterdir()):raise ValueError("use a fresh output directory")
    output.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    sets,cols=load(source,features)
    base=build_model("caresnet",in_channels=1,num_classes=5,dropout=0.,width_mult=1.,head="flatten",length=4096)
    state=torch.load(source/"stage_a.pt",map_location="cpu",weights_only=False)["state_dict"]
    base.load_state_dict(state);head=copy.deepcopy(base.fc).to(device).eval()
    for p in head.parameters():p.requires_grad_(False)
    model=PhysicsCorrection(len(cols)).to(device)
    model.fit_physics(sets["train"]["physical"].to(device))
    model=train_phase(model,head,sets,device,output/"P","P",args.p_epochs,3e-4)
    results=report("P",model,head,sets,device,output)
    model=train_phase(model,head,sets,device,output/"G","G",args.g_epochs,1e-4)
    results+=report("G",model,head,sets,device,output)
    pd.DataFrame(results).to_csv(output/"comparison.csv",index=False)
    (output/"protocol.json").write_text(json.dumps({"source":str(source),"features":str(features),
       "feature_columns":cols,"source_files_only_for_gradient":True,"calib_for_epoch_selection":True,
       "test_for_gradient_or_selection":False,"A_backbone_and_head_frozen":True,
       "P":"three-band physical auxiliary supervision and feature residual, gate=1",
       "G":"same residual with learned uncertainty-conditioned feature gate; only gate trained",
       "caveat":"24 correlated windows/file; physics uses eight-revolution context; single gearbox geometry"},indent=2),encoding="utf-8")
    print(pd.DataFrame(results).drop(columns="confusion").to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=ROOT/"015/b/outputs_40/pipeline")
    p.add_argument("--features",type=Path,default=ROOT/"016/outputs/features")
    p.add_argument("--output",type=Path,default=ROOT/"016/outputs/experiment")
    p.add_argument("--device",default="cuda")
    p.add_argument("--p-epochs",type=int,default=30)
    p.add_argument("--g-epochs",type=int,default=20)
    run(p.parse_args())
