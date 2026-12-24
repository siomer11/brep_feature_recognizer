"""Re-import transformed copies of a STEP and compare in original, physical face space."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from src.dataset.assembly_benchmark import _write_step
from src.desktop.engine import checkpoint
from src.instances.plate_graph import PlateGraph
from src.instances.plate_review import PlateRecognizer
from src.parsing.step_parser import STEPParser


def face_map(a,b,transform):
    # No face numbering or labels are assumed to survive re-export. Match
    # transformed area, normal and centroid; reject ambiguous mappings.
    if a.num_faces!=b.num_faces:
        raise ValueError(f"Different B-Rep cardinality {a.num_faces} vs {b.num_faces}")
    m=np.array([[transform.Value(i,j) for j in range(1,5)] for i in range(1,4)])
    scale=abs(transform.ScaleFactor())
    xyz=a.face_centroids@m[:,:3].T+m[:,3]
    normal=a.face_normals@m[:,:3].T/scale
    pos=cdist(xyz,b.face_centroids)
    area=np.abs(np.log((a.face_areas*scale**2)[:,None]/b.face_areas[None,:]))
    loss=pos/max(b.characteristic_scale,1e-8)+area
    # A cylinder's UV origin can move. Only planes have a fixed normal.
    planes=np.array([s["type_id"]==0 for s in a.face_analytical_info])
    loss[planes]+=cdist(normal[planes],b.face_normals)
    f,g=linear_sum_assignment(loss)
    if np.max(loss[f,g])>1.e-4 or any(np.sum(row<1.e-4)!=1 for row in loss):
        raise ValueError(f"Ambiguous physical mapping {np.max(loss[f,g])}")
    return dict(zip(g.tolist(),f.tolist())),float(pos[f,g].max())


def run(step,dest):
    torch.set_num_threads(3)
    dest.mkdir(exist_ok=True,parents=True)
    path=checkpoint("plate")
    net=PlateRecognizer(torch.load(path,weights_only=True,map_location="cpu"))
    parser=STEPParser(heal_topology=False)
    raw=parser.parse(step)
    original,_=net.predict(PlateGraph.from_solid(raw),evidence=False)
    signature={(tuple(r["face_ids"]),r["plate_label"]) for r in original}
    log=[]
    for tag,angle,scale,shift in (
        ("tilt",1.214,1.,(274.,-882.,390.)),
        ("small",2.048,.63,(-527.,390.,44.)),
        ("large",-1.2,1.87,(1250.,-470.,-122.)),
    ):
        transform=gp_Trsf()
        transform.SetRotation(gp_Ax1(gp_Pnt(),gp_Dir(3.,-5.,2.)),angle)
        transform.SetScaleFactor(scale)
        transform.SetTranslationPart(gp_Vec(*shift))
        shape=BRepBuilderAPI_Transform(raw.shape,transform,True).Shape()
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"rotated.step"
            _write_step(shape,file)
            sha=hashlib.sha256(file.read_bytes()).hexdigest()
            transformed=parser.parse(file)
        rows,_=net.predict(PlateGraph.from_solid(transformed),evidence=False)
        mapping,delta=face_map(raw,transformed,transform)
        predicted={(tuple(sorted(mapping[i] for i in r["face_ids"])),r["plate_label"]) for r in rows}
        misses=sorted(signature-predicted)
        log.append(dict(variant=tag,scale=scale,angle_rad=angle,translation_mm=shift,
                        sha256=sha,max_centroid_delta_mm=delta,original=len(signature),
                        predicted=len(predicted),matched=len(signature&predicted),missing=misses,
                        new=sorted(predicted-signature)))
        print(tag,delta,len(signature),len(predicted),len(misses),flush=True)
        (dest/"roundtrip.json").write_text(json.dumps(log,indent=2,ensure_ascii=False),encoding="utf-8")
    if any(r["missing"] or r["new"] for r in log):
        raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",type=Path)
    p.add_argument("dest",type=Path)
    run(**vars(p.parse_args()))
