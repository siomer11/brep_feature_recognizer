"""Train the solid contour network on the official training subset only."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from torch.nn import functional as F
import numpy as np
from src.instances.profile_review import ProfileHead,VERSION
from src.instances.data import file_sha256
from scripts.collect_profiles import fingerprint


def load_training(root,folder):
    directory=root/folder
    path=directory/"training.json"
    provenance=json.loads(path.read_text(encoding="utf-8"))
    digest=fingerprint()
    if (provenance["code"]!=digest or provenance["version"]!=VERSION or
            file_sha256(root/"train_manifest.json")!=provenance["manifest"]):
        raise ValueError("Invalid training descriptor cache")
    rows,labels=[],[]
    for name in provenance["files"]:
        with np.load(directory/name,allow_pickle=False) as z:
            if str(z["code"])!=digest or str(z["version"])!=VERSION:
                raise ValueError(f"{name} incompatible training data")
            rows.append(z["x"])
            labels.append(z["y"])
    if sum(map(len,rows))!=provenance["instances"]:
        raise ValueError("Invalid instance count")
    source={k:provenance[k] for k in ("code","version","parts","instances","manifest")}
    source.update(training_sha256=file_sha256(path),excluded=len(provenance["excluded"]))
    return rows,labels,source


def fit(args,seed,features,classes,training):
    start=time.perf_counter()
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device=torch.device(args.device)
    train_files=len(features)-args.reserve
    if train_files<1:
        raise ValueError("No training files left")
    begin=sum(map(len,features[:train_files]))
    x=torch.from_numpy(np.concatenate(features)).to(device)
    y=torch.from_numpy(np.concatenate(classes)).to(device,dtype=torch.long)
    dim=x.shape[1]
    model=ProfileHead(dim,args.width,args.dropout).to(device)
    std,mean=torch.std_mean(x[:begin],dim=0)
    model.center.copy_(mean)
    model.scale.copy_(std.clamp_min(.002))
    weight=torch.bincount(y[:begin],minlength=24).float().clamp_min(1).pow(-args.balance)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=args.lr*.05)
    report=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        order=torch.randperm(begin,device=device)
        losses=[]
        for ids in order.split(args.batch):
            logits=model(x[ids])
            loss=F.cross_entropy(logits,y[ids],weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        if epoch==1 or epoch%5==0 or epoch==args.epochs:
            model.eval()
            line=dict(seed=seed,epoch=epoch,loss=float(torch.stack(losses).mean()),
                      elapsed=round(time.perf_counter()-start,1))
            if args.reserve:
                with torch.no_grad():
                    pred=model(x[begin:])
                    errors=pred.argmax(1)!=y[begin:]
                    line.update(reserve=len(errors),wrong=int(errors.sum()),
                                ce=float(F.cross_entropy(pred,y[begin:])))
            print(line,flush=True)
            report.append(line)
    spec=dict(dim=dim,width=args.width,dropout=args.dropout)
    training=dict(training,epochs=args.epochs,batch=args.batch,lr=args.lr,device=str(device),
                  balance=args.balance,reserve_files=args.reserve,used_instances=begin)
    checkpoint=dict(version=VERSION,seed=seed,training=training,spec=spec,history=report,
                    state=model.cpu().state_dict())
    args.dest.mkdir(exist_ok=True,parents=True)
    torch.save(checkpoint,args.dest/f"head_{seed}.pt")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--folder",default="profiles")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--width",type=int,default=192)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--dropout",type=float,default=.10)
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--reserve",type=int,default=0,help="Reserve this many training chunks for diagnostics")
    p.add_argument("--balance",type=float,default=.18)
    args=p.parse_args()
    data=load_training(args.root,args.folder)
    for seed in args.seeds:
        fit(args,seed,*data)
