"""Frozen CAResNet plus separately learned envelope-order branch and fusion."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"007"),str(ROOT)]
from inference import DiagnosticPipeline
from pipeline_eval import export_stream, metrics, paired_transitions, write_json
from windgear.data.dataset import build_datasets
from windgear.config import set_seed


@torch.no_grad()
def order_spectrum(x,speed,sample_rate=48000):
    """32 nominal orders, each with five neighboring spectral bins; no label-selected order."""
    signal=x[:,0].float()
    n=signal.shape[1]
    spectrum=torch.fft.fft(signal)
    mask=torch.zeros(n,device=x.device)
    mask[0]=1
    mask[1:(n+1)//2]=2
    if n%2==0: mask[n//2]=1
    envelope=torch.fft.ifft(spectrum*mask).abs()
    envelope=envelope-envelope.mean(1,keepdim=True)
    power=torch.fft.rfft(envelope*torch.hann_window(n,device=x.device)).abs()
    denom=power[:,1:min(power.shape[1],35)].square().mean(1).sqrt().clamp_min(1e-8)
    order=torch.arange(1,33,device=x.device)[None,:]
    center=(speed[:,None]*order*n/sample_rate).round().long()
    offsets=torch.arange(-2,3,device=x.device)
    bins=(center[:,:,None]+offsets).clamp(0,power.shape[1]-1)
    gathered=power.gather(1,bins.reshape(len(x),-1)).reshape(len(x),32,5)
    return torch.log1p(gathered/denom[:,None,None]).reshape(len(x),160)


class OrderBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(160))
        self.register_buffer("std",torch.ones(160))
        self.net=nn.Sequential(nn.Linear(160,64),nn.GELU(),nn.Linear(64,32),nn.GELU())
        self.head=nn.Linear(32,5)
        self.fusion=nn.Sequential(nn.Linear(32+5,32),nn.GELU(),nn.Linear(32,5))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def fit(self,train):
        self.mean.copy_(train.mean(0))
        self.std.copy_(train.std(0,unbiased=False).clamp_min(1e-4))

    def forward(self,orders,base_logits):
        h=self.net(((orders-self.mean)/self.std).clamp(-10,10))
        spectral=self.head(h)
        fused=base_logits+self.fusion(torch.cat([h,base_logits],1))
        return spectral,fused


def run(source,output,device,epochs):
    source,output,device=Path(source),Path(output),torch.device(device)
    if output.exists() and any(output.iterdir()): raise ValueError("Use a fresh output directory")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    set_seed(0,deterministic=True)
    baseline=DiagnosticPipeline(source/"final_model.pt",device)
    datasets=build_datasets(baseline.cfg,run_quality=False)
    prepared={}
    for split,ds in datasets.items():
        chunks=[]
        for start in range(0,len(ds),64):
            x=torch.from_numpy(ds.x[start:start+64]).to(device)
            speed=torch.tensor(ds.meta.speed.iloc[start:start+64].to_numpy(),dtype=torch.float32,device=device)
            chunks.append(order_spectrum(x,speed).cpu())
        cache=torch.load(source/"feature_cache"/f"{split}.pt",map_location="cpu",weights_only=False)
        base=pd.read_csv(source/"A"/f"{split}.csv")
        if list(base.sample_id)!=list(cache["meta"].sample_id): raise ValueError("Window IDs differ")
        names=baseline.cfg["data"]["class_names"]
        logits=torch.tensor(base[[f"logit_{n}" for n in names]].to_numpy(),dtype=torch.float32)
        prepared[split]=(torch.cat(chunks),logits,cache)
    model=OrderBranch().to(device)
    model.fit(prepared["train"][0].to(device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    best={"spectral":(-1.,0),"fusion":(-1.,0)}
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        order,base,cache=prepared["train"]
        for ids in torch.randperm(len(order)).split(64):
            y=cache["labels"][ids].to(device)
            spectral,fused=model(order[ids].to(device),base[ids].to(device))
            loss=F.cross_entropy(spectral,y)+F.cross_entropy(fused,y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            order,base,cache=prepared["calib"]
            spectra,fused=model(order.to(device),base.to(device))
            scores={"spectral":float(f1_score(cache["labels"],spectra.argmax(1).cpu(),average="macro")),
                    "fusion":float(f1_score(cache["labels"],fused.argmax(1).cpu(),average="macro"))}
        row={"epoch":epoch,"loss":float(np.mean(losses)),**{f"calib_{k}_f1":v for k,v in scores.items()}}
        history.append(row)
        print(json.dumps(row),flush=True)
        for name,score in scores.items():
            if score>best[name][0]+1e-8:
                best[name]=(score,epoch)
                torch.save({"state_dict":model.state_dict(),"cfg":baseline.cfg,"epoch":epoch,"calib_f1":score},output/f"{name}_best.pt")
    pd.DataFrame(history).to_csv(output/"history.csv",index=False)
    results=[]
    for name in ("spectral","fusion"):
        model.load_state_dict(torch.load(output/f"{name}_best.pt",map_location=device,weights_only=False)["state_dict"])
        model.eval()
        for split,(order,base,cache) in prepared.items():
            parts=[]
            with torch.no_grad():
                for ids in torch.arange(len(order)).split(64):
                    s,f=model(order[ids].to(device),base[ids].to(device))
                    parts.append((s if name=="spectral" else f).cpu().numpy())
            logits=np.concatenate(parts)
            pred={"logits":logits,"pooled":order.numpy(),"gate_mean":np.zeros(len(order)),
                  "gate_std":np.zeros(len(order)),"risk":np.full(len(order),np.nan),"residual_ratio":np.zeros(len(order))}
            frame=export_stream(output/name/f"{split}.csv",cache,pred,baseline.cfg["data"]["class_names"])
            m=metrics(frame,baseline.cfg["data"]["class_names"])
            prior=pd.read_csv(source/"A"/f"{split}.csv")
            results.append({"model":name,"split":split,"accuracy":m["accuracy"],"macro_f1":m["macro_f1"],
                            "file_accuracy":m["file_accuracy"],"recall_missing_tooth":m["recall"]["missing_tooth"],
                            "recall_wear":m["recall"]["wear"],**paired_transitions(prior,frame)})
    pd.DataFrame(results).to_csv(output/"comparison.csv",index=False)
    write_json(output/"selection.json",{"calib_best":best,"test_used_for_selection":False})
    print(pd.DataFrame(results).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(ROOT/"007"/"outputs"/"pipeline_007"))
    p.add_argument("--output",default=str(ROOT/"011"/"outputs"/"dual_branch"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=25)
    a=p.parse_args()
    run(a.source,a.output,a.device,a.epochs)
