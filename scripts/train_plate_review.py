"""Fit and select independent plate review heads on CAD train/dev only."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import torch.nn.functional as F
import numpy as np
from src.instances.plate_network import Panel, ReviewHead


def prepare(path,labels=None):
    data=np.load(path,allow_pickle=False)
    y=data["y"]
    if y.dtype.kind in "US":
        if labels is None:
            labels=sorted(set(y.tolist()))
        targets=torch.tensor([labels.index(s) for s in y])
    else:
        labels=[]
        targets=torch.tensor(y,dtype=torch.float32)
    return torch.from_numpy(data["X"]),targets,data["names"].tolist(),labels


def fit(train,dev,seed,epochs,labels,prior_dropout):
    x,y=train
    n=len(labels)
    torch.manual_seed(seed)
    head=ReviewHead(x.shape[1],n or 1)
    head.center.copy_(x.mean(0))
    head.scale.copy_(x.std(0).clamp_min(.08))
    optimizer=torch.optim.AdamW(head.parameters(),lr=.004,weight_decay=.005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0003)
    if n:
        weight=(y.bincount().float().mean()/y.bincount()).sqrt()
        loss_fn=lambda z,b:F.cross_entropy(z,b,weight=weight)
    else:
        weight=((1-y).sum()/y.sum()).sqrt()
        loss_fn=lambda z,b:F.binary_cross_entropy_with_logits(z[:,0],b,pos_weight=weight)
    best=(float("inf"),float("inf"))
    state=None
    for epoch in range(epochs):
        head.train()
        for batch in torch.randperm(len(x)).split(384):
            inputs=x[batch]
            if prior_dropout:
                inputs[torch.rand(len(batch))<.25,-prior_dropout:]=0.
            loss=loss_fn(head(inputs),y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        head.eval()
        with torch.no_grad():
            z=head(dev[0])
            errors=int(((z.argmax(1) if n else (z[:,0]>0))!=dev[1]).sum())
            key=(errors,float(loss_fn(z,dev[1])))
            if key<best:
                best=key
                state=copy.deepcopy(head.state_dict())
                selected=epoch+1
    print(seed,selected,best,flush=True)
    return state,dict(seed=seed,epoch=selected,dev_errors=best[0],loss=best[1])


def train_heads(data,dest,epochs=40,seeds=(41,53,67),prior_dropout=0):
    torch.set_num_threads(1)
    x,y,fields,labels=prepare(data/"train.npz")
    v,w,columns,classes=prepare(data/"dev.npz",labels)
    assert columns==fields and labels==classes and torch.isfinite(x).all() and torch.isfinite(v).all()
    train_ids=np.load(data/"train.npz")["origin"]
    dev_ids=np.load(data/"dev.npz")["origin"]
    if train_ids.dtype.kind in "iu" and np.intersect1d(train_ids,dev_ids).size:
        raise ValueError("Overlapping train/development coupon seeds")
    jobs=[fit((x,y),(v,w),seed,epochs,labels,prior_dropout) for seed in seeds]
    bundle=dict(fields=fields,labels=labels,threshold=.5,states=[s for s,_ in jobs])
    with torch.no_grad():
        prob=Panel(bundle)(v)
        if labels:
            scores,pred=prob.max(1)
            errors=int((pred!=w).sum())
            confusions={}
            for a,b in zip(w[pred!=w],pred[pred!=w]):
                key=labels[a]+" → "+labels[b]
                confusions[key]=confusions.get(key,0)+1
        else:
            prob=prob[:,0]
            # Prefer the default cutoff if several give equal development errors.
            _,_,threshold=min((int(2*((prob>=k)&(w==0)).sum()+((prob<k)&(w==1)).sum()),abs(.5-k),k)
                              for k in [i/100 for i in range(5,96)])
            bundle["threshold"]=threshold
            pred=prob>=threshold
            errors=int((pred!=w).sum())
            confusions=dict(fp=int((pred&(w==0)).sum()),fn=int((~pred&(w==1)).sum()))
    dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save(bundle,dest)
    report=dict(data=str(data),features=fields,labels=labels,train=len(y),dev=len(w),epochs=epochs,
                selected=[m for _,m in jobs],dev_errors=errors,confusions=confusions,
                threshold=bundle["threshold"],sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    dest.with_suffix(".json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(dest,len(x),len(v),bundle["threshold"],errors,confusions,flush=True)
    return bundle


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--prior-dropout",type=int,default=0)
    args=p.parse_args()
    train_heads(args.data,args.dest,args.epochs,prior_dropout=args.prior_dropout)
