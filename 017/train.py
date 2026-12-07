"""Train full physical five-class head and compare frozen 014 confidence fusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
NAMES=("healthy","broken","missing_tooth","root_crack","wear")
SPLITS=("train","calib","test","test_ood")


class BandNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(2,16,7,stride=2,padding=3),nn.BatchNorm1d(16),nn.GELU(),
          nn.Conv1d(16,24,5,stride=2,padding=2),nn.BatchNorm1d(24),nn.GELU(),
          nn.Conv1d(24,32,5,stride=2,padding=2),nn.BatchNorm1d(32),nn.GELU(),
          nn.Conv1d(32,32,3,stride=2,padding=1),nn.GELU(),nn.AdaptiveAvgPool1d(8))

    def forward(self,x):return self.net(x).flatten(1)


class PhysicalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("severity_mean",torch.zeros(22))
        self.register_buffer("severity_std",torch.ones(22))
        self.bands=nn.ModuleList(BandNet() for _ in range(3))
        self.head=nn.Sequential(nn.Linear(3*32*8+22,128),nn.LayerNorm(128),nn.GELU(),
                                nn.Dropout(.1),nn.Linear(128,5))

    def fit_severity(self,source):
        self.severity_mean.copy_(source.mean(0))
        self.severity_std.copy_(source.std(0,unbiased=False).clamp_min(1e-4))

    def forward(self,spectrum,severity):
        components=[net(spectrum[:,[i,i+3],:]) for i,net in enumerate(self.bands)]
        z=((severity-self.severity_mean)/self.severity_std).clamp(-10,10)
        return self.head(torch.cat([*components,z],1))


def augment(spectrum,severity,labels):
    """One source-only copy with protected fault orders and background perturbation."""
    s=spectrum.clone();v=severity.clone();device=s.device
    n_bins=s.shape[-1]
    peaks=torch.tensor([round(3.125*h*8) for h in (1,2,3,4)],device=device)
    protected=torch.zeros(n_bins,device=device,dtype=torch.bool)
    for peak in peaks:protected[max(0,int(peak)-5):int(peak)+6]=True
    for peak in peaks:
        lo=max(0,int(peak)-2);hi=min(n_bins,int(peak)+3)
        s[:,:,lo:hi]*=torch.empty((len(s),6,1),device=device).uniform_(.8,1.2)
    # Class-dependent bump coefficients follow the paper; only training inputs are augmented.
    coeff=torch.tensor([.3,.3,.3,.1,.2],device=device)[labels]
    selected=peaks[torch.randint(0,len(peaks),(len(s),),device=device)].clone()
    available=torch.nonzero(~protected,as_tuple=False).flatten()
    healthy=labels.eq(0)
    if healthy.any():
        selected[healthy]=available[torch.randint(0,len(available),(int(healthy.sum()),),device=device)]
    for i,peak in enumerate(selected.tolist()):
        lo=max(0,peak-2);hi=min(n_bins,peak+3)
        gaussian=torch.exp(-.5*((torch.arange(lo,hi,device=device)-peak)/1.25)**2)
        s[i,:,lo:hi]+=coeff[i]*torch.rand((),device=device)*gaussian
    mask_rate=torch.where(labels.eq(0),.05,.20)
    mask=(torch.rand((len(s),6,n_bins),device=device)<mask_rate[:,None,None]) & ~protected[None,None,:]
    s.masked_fill_(mask,0)
    s=s/s.amax(-1,keepdim=True).clamp_min(1e-8)
    v+=.05*torch.randn_like(v)
    return s,v


def load(data):
    sets={}
    for split in SPLITS:
        meta=pd.read_csv(data/f"{split}.csv")
        with np.load(data/f"{split}.npz") as z:
            ids=z["sample_ids"].astype(str)
            if not np.array_equal(ids,meta.sample_id.astype(str).to_numpy()):raise ValueError(f"IDs mismatch {split}")
            labels=z["labels"].astype(np.int64)
            if not np.array_equal(labels,meta.y_true.to_numpy()):raise ValueError(f"labels mismatch {split}")
            sets[split]={"spectra":torch.tensor(z["spectra"],dtype=torch.float32),
                         "severity":torch.tensor(z["severity"],dtype=torch.float32),
                         "labels":torch.tensor(labels,dtype=torch.long),"meta":meta}
    return sets


@torch.no_grad()
def infer(model,part,device):
    model.eval();values=[]
    for ids in torch.arange(len(part["labels"])).split(64):
        values.append(model(part["spectra"][ids].to(device),part["severity"][ids].to(device)).cpu())
    return torch.cat(values)


def score(logits,labels):
    return float(f1_score(labels.numpy(),logits.argmax(1).numpy(),labels=range(5),average="macro",zero_division=0))


def branch_014(source,split,meta):
    old=pd.read_csv(source/f"{split}.csv").set_index("sample_id")
    if old.index.has_duplicates or not set(meta.sample_id).issubset(set(old.index)):
        raise ValueError(f"014 IDs not aligned: {split}")
    old=old.loc[meta.sample_id.to_numpy()]
    if not np.array_equal(old.y_true.to_numpy(),meta.y_true.to_numpy()):
        raise ValueError(f"014 label mismatch: {split}")
    return torch.tensor(old[[f"logit_{name}" for name in NAMES]].to_numpy(),dtype=torch.float32)


def metrics(y,p):
    pred=p.argmax(1);cm=confusion_matrix(y,pred,labels=range(5))
    return {"accuracy":float(np.mean(pred==y)),"macro_f1":float(f1_score(y,pred,labels=range(5),average="macro",zero_division=0)),
            "wear_recall":float(cm[4,4]/max(1,cm[4].sum())),"crack_recall":float(cm[3,3]/max(1,cm[3].sum())),
            "confusion":json.dumps(cm.tolist())}


def ece(p,y,bins=10):
    conf=p.max(1);correct=p.argmax(1)==y
    return float(sum((m.sum()/len(y))*abs(correct[m].mean()-conf[m].mean())
       for lo,hi in zip(np.linspace(0,1,bins+1)[:-1],np.linspace(0,1,bins+1)[1:])
       if (m:=(conf>=lo)&(conf<(hi+1e-9))).any()))


def run(args):
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(2)
    data=args.data.resolve();output=args.output.resolve();source=args.source.resolve()
    if output.exists() and any(output.iterdir()):raise ValueError("use fresh output directory")
    output.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    sets=load(data)
    model=PhysicalHead().to(device)
    model.fit_severity(sets["train"]["severity"].to(device))
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    best=-1.;best_epoch=0;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();losses=[];train=sets["train"]
        for ids in torch.randperm(len(train["labels"])).split(32):
            s=train["spectra"][ids].to(device);v=train["severity"][ids].to(device)
            y=train["labels"][ids].to(device)
            aug_s,aug_v=augment(s,v,y)
            loss=.5*(F.cross_entropy(model(s,v),y)+F.cross_entropy(model(aug_s,aug_v),y))
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();losses.append(float(loss.detach()))
        val=infer(model,sets["calib"],device);f1=score(val,sets["calib"]["labels"])
        row={"epoch":epoch,"train_loss":float(np.mean(losses)),"calib_macro_f1":f1}
        history.append(row);print(json.dumps(row),flush=True)
        if f1>best+1e-8:
            best=f1;best_epoch=epoch
            torch.save({"state_dict":model.state_dict(),"epoch":epoch,"calib_macro_f1":f1},output/"best.pt")
        if epoch-best_epoch>=args.patience:break
    pd.DataFrame(history).to_csv(output/"history.csv",index=False)
    model.load_state_dict(torch.load(output/"best.pt",map_location=device,weights_only=False)["state_dict"])
    rows=[]
    for split in ("calib","test","test_ood"):
        part=sets[split];meta=part["meta"].copy();y=part["labels"].numpy()
        physical_logits=infer(model,part,device)
        original_logits=branch_014(source,split,meta)
        p_phy=physical_logits.softmax(1).numpy();p_014=original_logits.softmax(1).numpy()
        confidence_weight=p_phy.max(1)/(p_phy.max(1)+p_014.max(1))
        p_fused=confidence_weight[:,None]*p_phy+(1-confidence_weight[:,None])*p_014
        p_average=.5*(p_phy+p_014)
        pred_a=p_014.argmax(1);pred_p=p_phy.argmax(1)
        for name,pred_prob in (("014",p_014),("physics",p_phy),("average",p_average),("confidence_fusion",p_fused)):
            pred=pred_prob.argmax(1);counts=metrics(y,pred_prob)
            rows.append({"split":split,"model":name,"n_windows":len(y),"n_files":meta.file.nunique(),**counts,
                         "ece":ece(pred_prob,y),"fix_vs_014":int(np.sum((pred_a!=y)&(pred==y))),
                         "harm_vs_014":int(np.sum((pred_a==y)&(pred!=y)))})
            meta[f"pred_{name}"]=pred;meta[f"confidence_{name}"]=pred_prob.max(1)
        meta["physics_weight"]=confidence_weight
        meta["both_correct"]=(pred_a==y)&(pred_p==y)
        meta["physics_only_correct"]=(pred_a!=y)&(pred_p==y)
        meta["014_only_correct"]=(pred_a==y)&(pred_p!=y)
        meta["both_wrong"]=(pred_a!=y)&(pred_p!=y)
        for i,name in enumerate(NAMES):
            meta[f"p014_{name}"]=p_014[:,i];meta[f"pphys_{name}"]=p_phy[:,i];meta[f"pfused_{name}"]=p_fused[:,i]
        meta.to_csv(output/f"{split}.csv",index=False)
    result=pd.DataFrame(rows)
    result.to_csv(output/"comparison.csv",index=False)
    (output/"protocol.json").write_text(json.dumps({"physics":str(data),"014":str(source),
       "training":"physical branch uses train condition 1 only, source-only physics augmentation",
       "epoch_selection":"calib condition 2 20Hz macro-F1 only",
       "fusion":"paper max-softmax relative confidence; equal probability average as control",
       "test_used_for_training_or_selection":False,"best_epoch":best_epoch,
       "warning":"014 uses file-level physics; physical branch uses same-center 8-revolution context and 24 sampled windows per file; not exact paper replica"},indent=2),encoding="utf-8")
    print(result.drop(columns="confusion").to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"017/outputs/physics")
    p.add_argument("--source",type=Path,default=ROOT/"014/outputs_40/gate")
    p.add_argument("--output",type=Path,default=ROOT/"017/outputs/experiment")
    p.add_argument("--device",default="cuda");p.add_argument("--epochs",type=int,default=80)
    p.add_argument("--patience",type=int,default=12)
    run(p.parse_args())
