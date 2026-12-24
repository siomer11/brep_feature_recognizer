"""Build disjoint CAD-only training, development and hold-out families of plate coupons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.dataset.plate_coupons import RECIPES, EXTENDED, CONTEXT, coupon, parse_coupon
from src.instances.plate_graph import PlateGraph


def make(job):
    name,index,seed,directory=job
    path=directory/f"{name}_{index:04d}.pkl.gz"
    if path.exists():
        with gzip.open(path,"rb") as f:
            data=pickle.load(f)
        if data["seed"]!=seed:
            raise ValueError(f"{path}: different seed")
        return len(data["owners"]),len(data["labels"])-1
    try:
        part=coupon(name,seed)
        parsed,owners,labels=parse_coupon(part)
        graph=PlateGraph.from_solid(parsed)
        raw=SimpleNamespace(**{key:val for key,val in vars(parsed).items() if key not in ("shape","faces","edges")})
        tmp=path.with_suffix(".partial")
        with gzip.open(tmp,"wb",compresslevel=2) as f:
            pickle.dump(dict(raw=raw,owners=owners,labels=labels,recipe=name,seed=seed),f)
        tmp.replace(path)
        return len(owners),len(labels)-1
    except Exception as e:
        return f"{name} {index} {seed} {e!r}"


def main(args):
    totals=Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split,start,count in (("train",20260000,args.train),("dev",20270000,args.dev),
                                  ("test",20280000,args.test)):
            directory=args.output/split
            directory.mkdir(exist_ok=True,parents=True)
            recipes=RECIPES+EXTENDED+CONTEXT if args.context else (RECIPES+EXTENDED if args.extended else RECIPES)
            jobs=[(name,i,start+100*i+k,directory) for i in range(count) for k,name in enumerate(recipes)]
            for i,result in enumerate(pool.map(make,jobs),1):
                if isinstance(result,str):
                    print(result,flush=True)
                    totals["failed"]+=1
                else:
                    totals.update(parts=1,faces=result[0],operations=result[1])
                if i%100==0 or i==len(jobs):
                    print(split,i,totals,flush=True)
    if totals["failed"]:
        raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--train",type=int,default=80)
    p.add_argument("--dev",type=int,default=12)
    p.add_argument("--test",type=int,default=20)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--extended",action="store_true")
    p.add_argument("--context",action="store_true")
    main(p.parse_args())
