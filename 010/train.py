"""File-held-out benefit head and conditional gate for 009 correction."""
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
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "007"), str(ROOT / "009"), str(ROOT)]
from pipeline_model import CorrectionBranch, decision_features
from pipeline_data import encode, speed_folds
from pipeline_eval import predict, export_stream, metrics, paired_transitions, write_json
from inference import DiagnosticPipeline
from windgear.models import build_model
from windgear.data.dataset import build_datasets
from windgear.config import set_seed


class BenefitHead(nn.Module):
    def __init__(self, classes=5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3*classes+5, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


class BenefitGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3*5+5+1, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.)

    def forward(self, decision, benefit):
        return self.net(torch.cat([decision, benefit[:, None]], 1)).sigmoid().squeeze(1)


@torch.no_grad()
def collect(cache, head, branch, device, batch=64):
    rows = {k: [] for k in ("features", "delta", "decision", "a", "b")}
    for ids in torch.arange(len(cache["labels"])).split(batch):
        raw = cache["features"][ids].to(device)
        delta = branch(raw, cache["descriptors"][ids].to(device))
        a = head(raw.flatten(1))
        b = head((raw+delta).flatten(1))
        values = (raw, delta, decision_features(a,b,raw,delta), a, b)
        for key, value in zip(rows, values):
            rows[key].append(value.cpu())
    return {**{k:torch.cat(v) for k,v in rows.items()}, "labels":cache["labels"], "meta":cache["meta"]}


def fit_fold_branch(train, calib, head, device, epochs, align_weight):
    branch = CorrectionBranch().to(device)
    branch.fit_normalization(train["descriptors"].to(device))
    optim = torch.optim.AdamW(branch.parameters(), lr=1e-4, weight_decay=1e-4)
    speeds = torch.tensor(train["meta"].speed.to_numpy(), device=device)
    best, best_state = -1., copy.deepcopy(branch.state_dict())
    # One training speed per fold: alignment loss is correctly zero, not invented.
    for _ in range(epochs):
        branch.train()
        for ids in torch.randperm(len(train["labels"])).split(50):
            raw, desc, y = [train[k][ids].to(device) for k in ("features", "descriptors", "labels")]
            delta = branch(raw, desc)
            a = head(raw.flatten(1)).detach()
            z = head((raw+delta).flatten(1))
            ce, base_ce = F.cross_entropy(z,y,reduction="none"),F.cross_entropy(a,y,reduction="none")
            loss = ce.mean()+.5*(F.relu(ce-base_ce)*a.argmax(1).eq(y)).mean()
            loss = loss+.01*delta.square().mean()/raw.square().mean().clamp_min(1e-6)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        p = collect(calib,head,branch,device)["b"].argmax(1)
        score = f1_score(calib["labels"],p,average="macro",zero_division=0)
        if score > best:
            best,best_state=score,copy.deepcopy(branch.state_dict())
    branch.load_state_dict(best_state)
    return branch.eval(),float(best)


@torch.no_grad()
def predict_gate(cache, head, branch, benefit_head, gate, device):
    values={k:[] for k in ("logits","pooled","gate_mean","gate_std","risk","residual_ratio")}
    for ids in torch.arange(len(cache["labels"])).split(64):
        raw=cache["features"][ids].to(device)
        delta=branch(raw,cache["descriptors"][ids].to(device))
        a=head(raw.flatten(1))
        b=head((raw+delta).flatten(1))
        decision=decision_features(a,b,raw,delta)
        benefit=benefit_head(decision).sigmoid()
        weight=gate(decision,benefit)
        effective=weight[:,None,None]*delta
        logits=head((raw+effective).flatten(1))
        current=(logits,(raw+effective).mean(-1),weight,torch.zeros_like(weight),benefit,
                 effective.square().mean((1,2)).sqrt()/raw.square().mean((1,2)).sqrt().clamp_min(1e-6))
        for key,value in zip(values,current):
            values[key].append(value.cpu().numpy())
    return {k:np.concatenate(v) for k,v in values.items()}


def run(source, corrected, output, device, fold_epochs, head_epochs, gate_epochs):
    source,corrected,output,device=Path(source),Path(corrected),Path(output),torch.device(device)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    set_seed(0,deterministic=True)
    main=DiagnosticPipeline(source/"final_model.pt",device)
    datasets=build_datasets(main.cfg,run_quality=False)
    oof=[]
    for i,(tr,held) in enumerate(speed_folds(datasets["train"].meta)):
        fold_dir=output/f"fold_{i}"
        fold_dir.mkdir()
        checkpoint=torch.load(source/"oof"/f"fold_{i}"/"stage_a_best.pt",map_location=device,weights_only=False)
        model=build_model("caresnet",in_channels=1,num_classes=5,dropout=0.,width_mult=1.,head="flatten",length=4096).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval().requires_grad_(False)
        train=encode(model,datasets["train"].subset(tr),device)
        calib=encode(model,datasets["calib"],device)
        held_cache=encode(model,datasets["train"].subset(held),device)
        branch,val=fit_fold_branch(train,calib,model.fc,device,fold_epochs,.1)
        torch.save({"state_dict":branch.state_dict(),"calib_f1":val},fold_dir/"branch.pt")
        write_json(fold_dir/"manifest.json",{"train_files":sorted(set(train["meta"].file)),
                   "held_files":sorted(set(held_cache["meta"].file)),"calib_used_for_gradient":False})
        if set(train["meta"].file)&set(held_cache["meta"].file):
            raise ValueError("OOF file leakage")
        fold=collect(held_cache,model.fc,branch,device)
        fold["fold_id"]=i
        torch.save(fold,fold_dir/"held.pt")
        oof.append((fold,copy.deepcopy(model.fc).eval().requires_grad_(False)))
        print(json.dumps({"fold":i,"calib_f1":val,"held_windows":len(held)}),flush=True)
    decisions=torch.cat([fold["decision"] for fold,_ in oof]).to(device)
    a=torch.cat([fold["a"] for fold,_ in oof])
    b=torch.cat([fold["b"] for fold,_ in oof])
    y=torch.cat([fold["labels"] for fold,_ in oof])
    benefit=(a.argmax(1).ne(y)&b.argmax(1).eq(y)).float().to(device)
    harm=(a.argmax(1).eq(y)&b.argmax(1).ne(y)).float().to(device)
    write_json(output/"oof_counts.json",{"windows":len(y),"benefit":int(benefit.sum()),"harm":int(harm.sum())})
    if int(benefit.sum()) == 0:
        write_json(output/"blocked.json",{"reason":"No file-held-out wrong-to-right corrections; benefit head has no positive labels.",
                   "next_step":"Improve 009 correction on held-out training speed before training a gate."})
        print("STOP: no OOF correction benefit; gate training would be unsupported",flush=True)
        return
    benefit_head=BenefitHead().to(device)
    opt=torch.optim.AdamW(benefit_head.parameters(),lr=1e-3)
    for epoch in range(head_epochs):
        losses=[]
        for ids in torch.randperm(len(benefit),device=device).split(64):
            loss=F.binary_cross_entropy_with_logits(benefit_head(decisions[ids]),benefit[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print(json.dumps({"head_epoch":epoch+1,"bce":float(np.mean(losses))}),flush=True)
    benefit_head.eval().requires_grad_(False)
    branch=CorrectionBranch().to(device)
    branch.load_state_dict(torch.load(corrected/"best.pt",map_location=device,weights_only=False)["branch"])
    branch.eval().requires_grad_(False)
    calib_cache=torch.load(source/"feature_cache"/"calib.pt",map_location="cpu",weights_only=False)
    gate=BenefitGate().to(device)
    optimizer=torch.optim.AdamW(gate.parameters(),lr=1e-4)
    best=-1.
    history=[]
    def score():
        result=predict_gate(calib_cache,main.backbone.fc,branch,benefit_head,gate,device)
        return float(f1_score(calib_cache["labels"],result["logits"].argmax(1),average="macro",zero_division=0))
    best=score()
    best_epoch=0
    torch.save(gate.state_dict(),output/"gate_best.pt")
    for epoch in range(1,gate_epochs+1):
        gate.train()
        losses=[]
        for fold,head in oof:
            for ids in torch.randperm(len(fold["labels"])).split(64):
                raw,delta,decision,labels=[fold[k][ids].to(device) for k in ("features","delta","decision","labels")]
                with torch.no_grad():
                    gain=benefit_head(decision).sigmoid()
                    base=head(raw.flatten(1))
                    corrected_logits=head((raw+delta).flatten(1))
                    ce_a=F.cross_entropy(base,labels,reduction="none")
                    ce_b=F.cross_entropy(corrected_logits,labels,reduction="none")
                    target=(ce_a-ce_b).div((ce_a+ce_b+.1)).clamp(-1,1).add(1).div(2)
                g=gate(decision,gain)
                z=head((raw+g[:,None,None]*delta).flatten(1))
                ce=F.cross_entropy(z,labels,reduction="none")
                loss=ce.mean()+.5*(F.relu(ce-ce_a)*base.argmax(1).eq(labels)).mean()+.1*F.mse_loss(g,target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
        val=score()
        history.append({"epoch":epoch,"loss":float(np.mean(losses)),"calib_macro_f1":val})
        print(json.dumps(history[-1]),flush=True)
        if val>best+1e-8:
            best,best_epoch=val,epoch
            torch.save(gate.state_dict(),output/"gate_best.pt")
    gate.load_state_dict(torch.load(output/"gate_best.pt",map_location=device,weights_only=True))
    gate.eval()
    pd.DataFrame(history).to_csv(output/"history.csv",index=False)
    torch.save({"benefit_head":benefit_head.state_dict(),"gate":gate.state_dict(),"branch":branch.state_dict(),
                "backbone":main.backbone.state_dict(),"cfg":main.cfg,"best_epoch":best_epoch},output/"final.pt")
    summary=[]
    for split in ("train","calib","test","test_ood"):
        cache=torch.load(source/"feature_cache"/f"{split}.pt",map_location="cpu",weights_only=False)
        pred=predict_gate(cache,main.backbone.fc,branch,benefit_head,gate,device)
        frame=export_stream(output/f"{split}.csv",cache,pred,main.cfg["data"]["class_names"])
        prior=pd.read_csv(corrected/f"{split}.csv")
        m=metrics(frame,main.cfg["data"]["class_names"])
        summary.append({"split":split,"accuracy":m["accuracy"],"macro_f1":m["macro_f1"],
                        "gate_std":float(frame.gate_mean.std()),**paired_transitions(prior,frame)})
    pd.DataFrame(summary).to_csv(output/"comparison.csv",index=False)
    write_json(output/"selection.json",{"best_epoch":best_epoch,"calib_macro_f1":best,
              "test_used_for_gradient_or_selection":False,"oof_benefit_count":int(benefit.sum())})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(ROOT/"007"/"outputs"/"pipeline_007"))
    p.add_argument("--correction",default=str(ROOT/"009"/"outputs"/"aligned"))
    p.add_argument("--output",default=str(ROOT/"010"/"outputs"/"trained"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--fold-epochs",type=int,default=8)
    p.add_argument("--head-epochs",type=int,default=20)
    p.add_argument("--gate-epochs",type=int,default=12)
    a=p.parse_args()
    run(a.source,a.correction,a.output,a.device,a.fold_epochs,a.head_epochs,a.gate_epochs)
