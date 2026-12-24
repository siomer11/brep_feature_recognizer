"""Train the geometric affinity expert. All free parameters use official train only."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from torch.nn import functional as F
import numpy as np
from src.instances.profile_network import ProfileLinks
from src.instances.profile_links import LINK_VERSION
from src.instances.data import file_sha256
from scripts.collect_profile_links import code_hash


def dataset(root,files,code):
    samples=[]
    for path in files:
        with np.load(root/"links"/path,allow_pickle=False) as archive:
            if str(archive["code"])!=code:
                raise ValueError(f"{path} stale cache")
            x,p,labels,owner=(archive[k] for k in ("x","p","labels","groups"))
            a=b=0
            for n in archive["sizes"]:
                n=int(n)
                samples.append((x[a:a+n],p[b:b+n*n].reshape(n,n,-1),labels[a:a+n],owner[a:a+n]))
                a+=n
                b+=n*n
            if (a,b)!=(len(x),len(p)):
                raise ValueError(f"{path} invalid sizes")
    return samples


def buckets(samples,budget,batch):
    # Sort locally, with no truncation. Limit quadratic padding of larger solids.
    samples.sort(key=lambda t:len(t[0]))
    result=[]
    while samples:
        n=len(samples[-1][0])
        b=min(len(samples),batch,max(1,budget//(n*n)))
        x=torch.zeros((b,n,samples[-1][0].shape[-1]),dtype=torch.float16)
        p=torch.zeros((b,n,n,samples[-1][1].shape[-1]),dtype=torch.float16)
        y=torch.full((b,n),-1,dtype=torch.long)
        groups=torch.full((b,n),-2,dtype=torch.long)
        for k in range(b):
            a,c,t,g=samples.pop()
            width=len(a)
            x[k,:width]=torch.from_numpy(a)
            p[k,:width,:width]=torch.from_numpy(c)
            y[k,:width]=torch.from_numpy(t)
            groups[k,:width]=torch.from_numpy(g)
        result.append((x,p,y,groups))
    return result


def load_data(args):
    torch.set_num_threads(1)
    directory=args.root/"links"
    path=directory/"training.json"
    rec=json.loads(path.read_text(encoding="utf-8"))
    code=code_hash()
    if (rec["code"]!=code or rec["version"]!=LINK_VERSION or
            rec["training"]!=file_sha256(args.root/"profiles/training.json") or
            rec["manifest"]!=file_sha256(args.root/"train_manifest.json")):
        raise ValueError("Invalid training archive")
    files=rec["files"][:args.limit]
    n=len(files)-args.reserve
    if n<=0 or args.reserve<0:
        raise ValueError("No training parts")
    def materialize(paths):
        rows=dataset(args.root,paths,code)
        return buckets(rows,args.budget,args.batch)
    train=materialize(files[:n])
    validation=materialize(files[n:])
    training=dict(code=code,manifest=rec["manifest"],archive=file_sha256(path),reserve_files=args.reserve,
                  train_files=n,parts=sum(len(b[0]) for b in train),batch=args.batch,budget=args.budget,
                  epochs=args.epochs,lr=args.lr,pair_weight=args.pair_weight)
    print(training,"batches",len(train),len(validation),flush=True)
    return train,validation,training


def apply(model,data,device):
    nodes,pair,y,group=(v.to(device,non_blocking=True) for v in data)
    valid=y>=0
    semantic,same=model(nodes.float(),pair.float(),valid)
    correct=(group[:,:,None]==group[:,None]) & (group[:,:,None]>=0)
    eligible=valid[:,:,None]&valid[:,None,:]&~torch.eye(y.shape[1],dtype=torch.bool,device=device)
    return semantic,same,y,correct,eligible,pair


@torch.no_grad()
def check(model,batches,device):
    model.eval()
    acc=torch.zeros(7,dtype=torch.long,device=device)
    for data in batches:
        scores,logits,y,correct,eligible,_=apply(model,data,device)
        cut=logits>=0
        labels=scores.argmax(-1)
        wrong=(labels!=y)&(y>=0)
        diff=(cut!=correct)&eligible
        acc+=torch.stack(((y>=0).sum(),wrong.sum(),(wrong&((y==24)|(labels==24))).sum(),
                          (diff&correct).sum(),(diff&~correct).sum(),
                          (eligible&correct).sum(),diff.any(2).any(1).sum()))
    total,err,stock,fn,fp,links,parts=acc.cpu().tolist()
    return dict(faces=total,semantic_errors=err,stock_errors=stock,missed=fn//2,extra=fp//2,
                positives=links//2,parts_with_link_errors=parts)


def fit(args,seed,train,reserve,training):
    start=time.perf_counter()
    torch.manual_seed(seed)
    rng=random.Random(seed)
    spec=dict(node_dim=train[0][0].shape[-1],pair_dim=train[0][1].shape[-1],
              width=args.width,heads=args.heads,depth=args.depth,links=args.links,dropout=args.dropout)
    device=torch.device(args.device)
    model=ProfileLinks(**spec).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=args.lr*.05)
    args.dest.mkdir(exist_ok=True,parents=True)
    order=list(range(len(train)))
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        rng.shuffle(order)
        totals=torch.zeros(2,device=device)
        for k in order:
            scores,same,y,correct,valid,pair=apply(model,train[k],device)
            ce=F.cross_entropy(scores.flatten(0,1),y.flatten(),ignore_index=-1)
            raw=F.binary_cross_entropy_with_logits(same,correct.float(),reduction="none")
            # Weigh physical contacts and interrupted planes/coaxial faces
            # equally on positive and negative pairs.
            important=(pair[...,1]>0)|(pair[...,18]>0)|(pair[...,20]>0)
            w=(1.+3.*important)*valid
            loss=(raw*w).sum()/w.sum().clamp_min(1.)
            optimizer.zero_grad(set_to_none=True)
            (ce+args.pair_weight*loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            totals+=torch.stack((ce.detach(),loss.detach()))
        schedule.step()
        ce,loss=(totals/len(train)).tolist()
        line=dict(seed=seed,epoch=epoch,semantic=round(ce,6),membership=round(loss,6),
                  elapsed=round(time.perf_counter()-start,1))
        if reserve:
            line.update(check(model,reserve,device))
        print(line,flush=True)
        history.append(line)
        if epoch==1 or epoch%args.snapshot==0 or epoch==args.epochs:
            target=args.dest/f"links_{seed}.pt"
            tmp=target.with_suffix(".partial")
            torch.save(dict(version=LINK_VERSION,spec=spec,training=training,epoch=epoch,seed=seed,
                            state={k:v.detach().cpu() for k,v in model.state_dict().items()},history=history),tmp)
            tmp.replace(target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--limit",type=int)
    p.add_argument("--reserve",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    p.add_argument("--batch",type=int,default=192)
    p.add_argument("--budget",type=int,default=130000)
    p.add_argument("--width",type=int,default=96)
    p.add_argument("--links",type=int,default=24)
    p.add_argument("--heads",type=int,default=6)
    p.add_argument("--depth",type=int,default=3)
    p.add_argument("--dropout",type=float,default=.08)
    p.add_argument("--lr",type=float,default=.0025)
    p.add_argument("--pair-weight",type=float,default=3.)
    p.add_argument("--epochs",type=int,default=25)
    p.add_argument("--snapshot",type=int,default=5)
    a=p.parse_args()
    batches=load_data(a)
    for seed in a.seeds:
        fit(a,seed,*batches)
