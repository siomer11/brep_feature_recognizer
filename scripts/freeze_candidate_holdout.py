"""Select an untouched official test subset by identity only, before any scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.import_mfinstseg_archive import import_member, read_partitions
from src.instances.data import file_sha256, read_label_record, validate_labels

ID = re.compile(rb"20\d{6}_\d{6}_\d+")
HEX = re.compile(rb"\b[a-f0-9]{64}\b")


def historical(root, output):
    ids, hashes, sources = set(), set(), []
    for path in sorted(root.rglob("*.json")):
        if path.is_relative_to(output) or "tmp" in path.name or not path.is_file():
            continue
        if not any(k in path.name.lower() for k in ("report", "manifest", "summary", "selection",
                                                    "official", "provenance", "val_parts", "cases")):
            continue
        raw = path.read_bytes()
        names = {x.decode() for x in ID.findall(raw)}
        if names:
            sources.append(dict(path=path.as_posix(), sha256=hashlib.sha256(raw).hexdigest()))
            ids.update(names)
            hashes.update(x.decode() for x in HEX.findall(raw))
    return ids, hashes, sources


def freeze(destination, count):
    from src.instances.training import read_manifest, save_json
    if (destination / "manifest.json").exists():
        raise FileExistsError("Use the existing frozen manifest or a fresh destination")
    public = Path("data/external_benchmarks")
    archive = public/"MFInstSeg/data2.zip"
    splits, _, source = read_partitions(public/"AAGNet/AAGNet-main/MFInstseg_partition")
    frozen = read_manifest("data/MFInstSeg_frozen/manifest.json")
    ids, hashes, audit = historical(Path("outputs"), destination.parent)
    for group in frozen["splits"].values():
        ids.update(x["part_id"] for x in group)
        hashes.update(x["step_sha256"] for x in group)
    ids.update(x["part_id"] for x in frozen["excluded"] if "part_id" in x)
    import torch
    for checkpoint in ("outputs/step_completion_20261214/step_completion.pt",
                       "outputs/cad_4090_reports/weight_search_18000/best.pt"):
        lineage = torch.load(checkpoint, map_location="cpu", weights_only=False)["provenance"]
        ids.update(lineage.get("train_part_ids", []))
        for split in ("train", "val"):
            hashes.update(lineage.get(split+"_step_hashes", []))
        audit.append(dict(path=checkpoint,sha256=file_sha256(checkpoint),
                          initialization=lineage.get("initialization",{}).get("kind")))
    candidates = set(splits["test"]) - ids - set(splits["train"]) - set(splits["val"])
    print("available after exclusions", len(candidates), flush=True)
    records, excluded = [], []
    def rank(name):
        return hashlib.sha256(("candidate-independent-v1:"+name).encode()).digest()
    with zipfile.ZipFile(archive) as z:
        for name in sorted(candidates, key=rank):
            if len(records) == count:
                break
            step, label = f"steps/{name}.step", f"labels/{name}.json"
            digest = hashlib.sha256(z.read(step)).hexdigest()
            if digest in hashes:
                excluded.append(name)
                continue
            import_member(z,z.getinfo(step),destination/step,expected_sha256=digest)
            import_member(z,z.getinfo(label),destination/label)
            checked = validate_labels(read_label_record(destination/label,name))
            items = checked["instances"]
            hashes.add(digest)
            records.append(dict(part_id=name, step_path=step,label_path=label, step_sha256=digest,
                                label_sha256=file_sha256(destination/label), num_faces=len(checked["semantic"]),
                                num_instances=len(items),class_ids=sorted({x["class_id"] for x in items})))
    if len(records)!=count:
        raise ValueError("Insufficient independent samples")
    save_json(destination/"manifest.json",dict(source="official_MFInstSeg", path_base=".",
              selection="candidate-independent-v1", archive_sha256=file_sha256(archive),
              split_source=source, history=audit, excluded_duplicates=excluded, available=len(candidates),
              scope="Official ID and byte-level audit against local records. No family IDs. "
                    "Verify STEP face order in load_instance_sample before inference.",
              splits=dict(train=[],val=[],test=records)))
    print("frozen",len(records),file_sha256(destination/"manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    freeze(args.destination, args.count)
