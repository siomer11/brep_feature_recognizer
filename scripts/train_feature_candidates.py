"""Supervise exact local mask alternatives; freeze all parameters of the step model."""
import argparse
import collections
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.instances.data import file_sha256
from src.instances.feature_candidates import CandidateHead, VERSION, TARGETS, examples
from src.instances.candidate_contour import OutlineHead, training_batch
from src.instances.training import manifest_digest, read_manifest, save_json


def load_training(args, checkpoint):
    manifest = read_manifest(args.manifest)
    records = manifest["splits"]["train"][:args.limit]
    forbidden = set(checkpoint["provenance"]["val_step_hashes"])
    for split in ("val","test"):
        forbidden.update(r["step_sha256"] for r in manifest["splits"][split])
    allowed = set(checkpoint["provenance"]["train_step_hashes"])
    actual = file_sha256(args.base)
    truth, batches = collections.Counter(), []
    for i, record in enumerate(records,1):
        path = args.inputs/(record["part_id"]+".pt")
        if record["step_sha256"] in forbidden or record["step_sha256"] not in allowed:
            raise ValueError(f"{path}: outside verified training lineage")
        until = time.monotonic() + args.wait
        while True:
            try:
                part = torch.load(path, map_location="cpu", weights_only=True)
                break
            except (FileNotFoundError, PermissionError):
                if time.monotonic() >= until:
                    raise
                time.sleep(1)
        if part["record"] != record or part["models"] != {"step":actual}:
            raise ValueError(f"{path}: cache mismatch")
        truth.update(t["class_id"] for t in part["truth"])
        batches.extend(training_batch(part, use_envelope=args.envelope) if args.outline else examples(part))
        if i%500 == 0:
            print("extracted", i, flush=True)
    inputs, targets = map(torch.cat, zip(*batches))
    counts = targets.bincount(minlength=25)
    summary = dict(parts=len(records), base_sha256=actual, manifest_digest=manifest_digest(args.manifest),
                   inputs=len(targets), negatives=int(counts[24]),
                   coverage={k:dict(exact=int(counts[k]), truth=truth[k]) for k in range(24)})
    if not torch.isfinite(inputs).all() or any(not counts[c] for c in TARGETS):
        raise ValueError(f"Missing positive supervision or invalid data {summary}")
    return inputs, targets, summary


def train(x, y, seed, epochs, outline=False):
    torch.manual_seed(seed)
    head = (OutlineHead if outline else CandidateHead)(x.shape[1]).to(x.device)
    head.center.copy_(x.mean(0))
    head.scale.copy_(x.std(0).clamp_min(.01))
    # Exact proposals are sparse, downweight abundant overlapping alternatives.
    weights = (y.bincount(minlength=24 if outline else 25).float().clamp_min(1)/1000).pow(-.33).clamp(.17, 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    for _ in range(epochs):
        for ids in torch.randperm(len(x),device=x.device).split(256 if outline else 1024):
            scores = head(x[ids])
            loss = torch.nn.functional.cross_entropy(scores,y[ids],weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return head.cpu().eval()


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    checkpoint = torch.load(args.base, map_location="cpu", weights_only=False)
    if "step_completion" not in checkpoint["model_config"] or "candidate_refiner" in checkpoint["model_config"]:
        raise ValueError("Expected the frozen step completion model")
    x, y, info = load_training(args,checkpoint)
    print(info,flush=True)
    save_json(args.output/"training.json",info)
    torch.save((x,y),args.output/"examples.pt")
    x, y = x.to(args.device), y.to(args.device)
    for seed in args.seeds:
        head = train(x,y,seed,args.epochs,args.outline)
        torch.save(dict(state=head.state_dict(),dim=x.shape[1], version=VERSION, training=info,
                        seed=seed,epochs=args.epochs,outline=args.outline,envelope=args.envelope),
                   args.output/f"head_{seed}.pt")
        print("trained",seed,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=Path("outputs/step_completion_20261214/step_completion.pt"))
    parser.add_argument("--manifest",type=Path,default=Path("data/MFInstSeg_frozen/manifest.json"))
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    parser.add_argument("--limit",type=int)
    parser.add_argument("--wait",type=int,default=0,help="Seconds to wait for each in-progress cache record")
    parser.add_argument("--epochs",type=int,default=36)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--outline",action="store_true")
    parser.add_argument("--envelope",action="store_true")
    main(parser.parse_args())
