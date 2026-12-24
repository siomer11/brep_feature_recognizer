"""Freeze a reproducible snapshot of the selected plate heads and contour teacher."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from src.instances.plate_review import VERSION, PlateRecognizer
from src.checkpoints import FEATURE_CANDIDATE_SHA256
from scripts.plate_training_data import frozen_state


def package(source,dest,link="links_v3.pt",review="class_v2.pt"):
    def read(name):
        return torch.load(source/name,map_location="cpu",weights_only=True)
    data=dict(schema=VERSION,prior=frozen_state(),link=read(link),review=read(review),
              prior_checkpoint_sha256=FEATURE_CANDIDATE_SHA256,
              training_source="procedural_boolean_coupons",seeds=[41,53,67])
    PlateRecognizer(data)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("wb") as stream:
        torch.save(data,stream)
    print(dest,hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--link",default="links_v3.pt")
    p.add_argument("--review",default="class_v2.pt")
    package(**vars(p.parse_args()))
