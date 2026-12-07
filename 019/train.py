"""Adapt the 014 pipeline with condition-2 20/25 Hz files; hold out 30/35 Hz files."""
from __future__ import annotations

import argparse
import importlib.util
import json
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
sys.path.insert(0,str(ROOT/"007"))
from pipeline_model import CorrectionBranch,decision_features
from windgear.models import build_model

spec=importlib.util.spec_from_file_location("gate014",ROOT/"014/train.py")
gate014=importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate014)
NAMES=("healthy","broken","missing_tooth","root_crack","wear")


def load_cache(source,split):
    x=torch.load(source/"feature_cache"/f"{split}.pt",map_location="cpu",weights_only=False)
    return {"feature":x["features"].float(),"descriptor":x["descriptors"].float(),
            "labels":x["labels"].long(),"meta":x["meta"].reset_index(drop=True)}


def subset(cache,ids):
    return {k:(v.iloc[ids].reset_index(drop=True) if k=="meta" else v[ids]) for k,v in cache.items()}


def join(parts):
    return {k:(pd.concat([p[k] for p in parts],ignore_index=True) if k=="meta" else torch.cat([p[k] for p in parts])) for k in parts[0]}


def score(logits,y):
    return float(f1_score(y.numpy(),logits.argmax(1).numpy(),labels=range(5),average="macro",zero_division=0))


@torch.no_grad()
def predict(cache,head,branch,gate,physical,device):
    head.eval();branch.eval()
    if gate is not None:gate.eval()
    values={k:[] for k in ("base","corrected","gated","gate_correction","gate_physical")}
    for ix in torch.arange(len(cache["labels"])).split(64):
        feature=cache["feature"][ix].to(device)
        descriptor=cache["descriptor"][ix].to(device)
        delta=branch(feature,descriptor)
        a=head(feature.flatten(1));b=head((feature+delta).flatten(1))
        if gate is None:
            z=b;gc=torch.ones(len(ix),device=device);gp=torch.ones(len(ix),device=device)
        else:
            risk=decision_features(a,b,feature,delta)
            z,gc,gp,_=gate(a,b,risk,physical[ix].to(device))
        for key,val in zip(values,(a,b,z,gc,gp)):values[key].append(val.cpu())
    return {k:torch.cat(v) for k,v in values.items()}


def report(name,cache,old,head,branch,gate,physical,device,output):
    pred=predict(cache,head,branch,gate,physical,device)
    y=cache["labels"].numpy();old_pred=old.numpy().argmax(1)
    rows=[];frame=cache["meta"][["sample_id","file","class","speed","y_true"]].copy()
    frame["pred_old014"]=old_pred
    for stage,key in (("adapted_A","base"),("adapted_B","corrected"),("adapted_014","gated")):
        prob=pred[key].softmax(1).numpy();guess=prob.argmax(1)
        frame[f"pred_{stage}"]=guess;frame[f"confidence_{stage}"]=prob.max(1)
        cm=confusion_matrix(y,guess,labels=range(5))
        rows.append({"split":name,"model":stage,"n_windows":len(y),"n_files":frame.file.nunique(),
                     "accuracy":float(np.mean(guess==y)),"macro_f1":score(pred[key],cache["labels"]),
                     "wear_recall":float(cm[4,4]/max(1,cm[4].sum())),
                     "fix_vs_old014":int(np.sum((old_pred!=y)&(guess==y))),
                     "harm_vs_old014":int(np.sum((old_pred==y)&(guess!=y))),
                     "confusion":json.dumps(cm.tolist())})
    frame["gate_correction"]=pred["gate_correction"].numpy()
    frame["gate_physical"]=pred["gate_physical"].numpy()
    frame.to_csv(output/f"{name}.csv",index=False)
    return rows


def run(args):
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(2)
    source=args.source.resolve();output=args.output.resolve()
    if output.exists() and any(output.iterdir()):raise ValueError("use fresh output directory")
    output.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    full={s:load_cache(source,s) for s in ("train","calib","test","test_ood")}
    # Two condition-2 files per class for training; speed 30 selects epoch, 35 is untouched final check.
    target=join([full["calib"],full["test"]])
    ood=full["test_ood"]
    speed=ood["meta"].speed.to_numpy()
    validation=subset(ood,np.flatnonzero(speed==30))
    test=subset(ood,np.flatnonzero(speed==35))
    if any(set(x["meta"].file)&set(y["meta"].file) for x,y in ((target,validation),(target,test),(validation,test))):
        raise ValueError("original-file leakage")
    # Equal source replay prevents forgetting the source fault classes.
    rng=np.random.default_rng(0);source_ids=[]
    for cls in range(5):
        ids=np.flatnonzero(full["train"]["labels"].numpy()==cls)
        source_ids.extend(rng.choice(ids,size=600,replace=False).tolist())
    replay=subset(full["train"],np.asarray(source_ids))
    training=join([target,replay])
    saved=torch.load(source/"stage_a.pt",map_location="cpu",weights_only=False)
    base=build_model("caresnet",in_channels=1,num_classes=5,dropout=0.,width_mult=1.,head="flatten",length=4096)
    base.load_state_dict(saved["state_dict"])
    head=base.fc.to(device)
    branch=CorrectionBranch(192).to(device)
    branch.load_state_dict(torch.load(source/"B/best.pt",map_location=device,weights_only=False)["state_dict"])
    branch.eval().requires_grad_(False)
    checkpoint=torch.load(args.gate,map_location=device,weights_only=False)
    gate=gate014.Gate(7).to(device)
    gate.load_state_dict(checkpoint["state_dict"])
    physics=gate014.load_physics(args.audit)
    prepared={}
    for name,part in (("target_train",target),("speed30_val",validation),("speed35_test",test)):
        p,_,_=gate014.attach(part["meta"],physics,checkpoint["physics_mean"],checkpoint["physics_std"])
        prepared[name]=p.float()
    opt=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=1e-4)
    best=-1.;best_epoch=0;history=[]
    for epoch in range(1,args.epochs+1):
        head.train();losses=[]
        for ids in torch.randperm(len(training["labels"])).split(128):
            feature=training["feature"][ids].to(device)
            label=training["labels"][ids].to(device)
            loss=F.cross_entropy(head(feature.flatten(1)),label)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            v=predict(validation,head,branch,gate,prepared["speed30_val"],device)
        f1=score(v["gated"],validation["labels"])
        row={"epoch":epoch,"train_loss":float(np.mean(losses)),"speed30_macro_f1":f1,
             "speed30_wear_recall":float((v["gated"].argmax(1)[validation["labels"].eq(4)]==4).float().mean())}
        history.append(row);print(json.dumps(row),flush=True)
        if f1>best+1e-8:
            best=f1;best_epoch=epoch
            torch.save({"head":head.state_dict(),"epoch":epoch,"speed30_macro_f1":f1},output/"best.pt")
        if epoch-best_epoch>=args.patience:break
    pd.DataFrame(history).to_csv(output/"history.csv",index=False)
    head.load_state_dict(torch.load(output/"best.pt",map_location=device,weights_only=False)["head"])
    rows=[]
    for name,part in (("target_train",target),("speed30_val",validation),("speed35_test",test)):
        # Original 014 predictions use the same sample IDs and original labels.
        old_parts=[pd.read_csv(args.gate.parent/f"{s}.csv") for s in (("calib","test") if name=="target_train" else ("test_ood",))]
        old_table=pd.concat(old_parts).set_index("sample_id")
        old=torch.tensor(old_table.loc[part["meta"].sample_id.to_numpy(),[f"logit_{c}" for c in NAMES]].to_numpy(),dtype=torch.float32)
        rows+=report(name,part,old,head,branch,gate,prepared[name],device,output)
    result=pd.DataFrame(rows);result.to_csv(output/"comparison.csv",index=False)
    base.fc.load_state_dict(head.cpu().state_dict())
    torch.save({"backbone":base.state_dict(),"correction":branch.cpu().state_dict(),
                "gate":gate.cpu().state_dict(),"physics_mean":checkpoint["physics_mean"],
                "physics_std":checkpoint["physics_std"],"classes":NAMES,
                "source_stage_a":str(source/"stage_a.pt"),"source_014_gate":str(args.gate),
                "best_epoch":best_epoch,"window_length":4096},output/"final_model.pt")
    (output/"protocol.json").write_text(json.dumps({"source":"014 gate, 007 A head and B correction trained on condition 1",
      "adaptation":"CAResNet head fine-tuned on condition-2 20/25 Hz files plus equal-size condition-1 source replay; B and 014 gate frozen",
      "validation":"condition-2 30 Hz original files; epoch selection only",
      "test":"condition-2 35 Hz original files; no gradient or epoch selection",
      "best_epoch":best_epoch,"caveat":"same gear geometry; target test files previously inspected in project; exploratory result"},indent=2),encoding="utf-8")
    print(result.drop(columns="confusion").to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=ROOT/"015/b/outputs_40/pipeline")
    p.add_argument("--gate",type=Path,default=ROOT/"014/outputs_40/gate/best.pt")
    p.add_argument("--audit",type=Path,default=ROOT/"015/a/outputs_40/audit/files.csv")
    p.add_argument("--output",type=Path,default=ROOT/"019/outputs/experiment")
    p.add_argument("--device",default="cuda");p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--patience",type=int,default=7);p.add_argument("--lr",type=float,default=1e-4)
    run(p.parse_args())
