"""Freeze a training-only contour corpus and a disjoint official development sample.

No official test labels are accessed here. STEP byte digests (including test)
prevent a duplicate export from entering the adaptive training sample.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.import_mfinstseg_archive import read_partitions, import_member
from src.instances.data import file_sha256, read_label_record, validate_labels

PUBLIC=ROOT/"data/external_benchmarks"
ARCHIVE=PUBLIC/"MFInstSeg/data2.zip"


def rank(name):
    return hashlib.sha256(("stock-profile-dev-v1:"+name).encode()).digest()


def save(path,data):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def build(out,count):
    splits,_,source=read_partitions(PUBLIC/"AAGNet/AAGNet-main/MFInstseg_partition")
    digest=file_sha256(ARCHIVE)
    train,dev,skips=[],[],[]
    seen=set()
    frozen=json.loads((ROOT/"data/MFInstSeg_frozen/manifest.json").read_text(encoding="utf-8"))
    used={r["part_id"] for split in frozen["splits"].values() for r in split}
    with zipfile.ZipFile(ARCHIVE) as z:
        def identity(name):
            path=f"steps/{name}.step"
            label=f"labels/{name}.json"
            if path not in z.NameToInfo or label not in z.NameToInfo:
                skips.append([name,"absent"])
                return None
            raw=hashlib.sha256(z.read(path)).hexdigest()
            if raw in seen:
                skips.append([name,"duplicate"])
                return None
            seen.add(raw)
            return dict(part_id=name,step_path=path,label_path=label,step_sha256=raw)
        # Exclude every official test geometry, without loading its annotations.
        for name in sorted(splits["test"]):
            identity(name)
        for name in sorted(splits["val"],key=rank):
            row=identity(name)
            if not row or name in used or len(dev)==count:
                continue
            for key in ("step_path","label_path"):
                path=row[key]
                info=import_member(z,z.getinfo(path),out/"dev"/path)
                if key=="label_path":
                    row["label_sha256"]=info["sha256"]
            checked=validate_labels(read_label_record(out/"dev"/row["label_path"],name))
            row.update(num_faces=len(checked["semantic"]),num_instances=len(checked["instances"]),
                       class_ids=sorted({x["class_id"] for x in checked["instances"]}))
            dev.append(row)
        if len(dev)!=count:
            raise ValueError("Insufficient independent validation parts")
        save(out/"dev"/"manifest.json",dict(source="official_MFInstSeg",path_base=".",split_source=source,
             archive_sha256=digest,selection="stock-profile-dev-v1",splits=dict(train=[],val=dev,test=[])))
        print("development",len(dev),flush=True)
        for name in sorted(splits["train"],key=rank):
            row=identity(name)
            if row:
                train.append(row)
    save(out/"train_manifest.json",dict(source="official_MFInstSeg",archive_sha256=digest,split_source=source,
         selection="stock-profile-dev-v1",excluded=skips,train=train))
    print("official train",len(train),"excluded",len(skips),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=2000)
    build(**vars(p.parse_args()))
